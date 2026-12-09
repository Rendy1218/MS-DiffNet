import os, time, math
import numpy as np
import torch

t0 = time.time()
WORK_DIR = os.environ.get("MSDIFFNET_WORK_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(WORK_DIR, "cache")
INNER_DIR = os.path.join(CACHE_DIR, "inner120_svd_ev7")
os.makedirs(INNER_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pack = np.load(os.path.join(CACHE_DIR, "raw_views_pack.npz"))
sites = pack["sites"].astype(np.int32)
y = pack["y"].astype(np.int32)
wf_groups = pack["wf_groups"].astype(np.int32)
kernel_28 = pack["kernel_28"].astype(np.float64)
UNIQUE_SITES = sorted(np.unique(sites).tolist())
VIEW_NAMES = ["AAL_F", "AAL_L", "CC200_F", "CC200_L", "HO_F", "HO_L", "Dosenbach_F", "Dosenbach_L"]
VIEWS_GPU = {vn: torch.tensor(pack[vn], dtype=torch.float64, device=DEVICE) for vn in VIEW_NAMES}
K28_GPU = torch.tensor(kernel_28, dtype=torch.float64, device=DEVICE)

COMBO_PAIRS = [(i, j) for i in range(7) for j in range(i, 7)]
NET_TO_COMBOS = [[b for b, (i, j) in enumerate(COMBO_PAIRS) if i == r or j == r] for r in range(7)]
D_FULL = 1024


def compute_ev7_fast(src_idx, tgt_idx):
    """Fast GPU-assisted 5-fold site-grouped 7-network disease evidence (exact methods.tex Sec 2.4)."""
    src_sites = sorted(np.unique(sites[src_idx]).tolist())
    site_folds = [src_sites[i::5] for i in range(5)]
    I7 = np.eye(7, dtype=np.float64)

    # Pre-index source sites
    site_m1 = {s: torch.tensor(src_idx[(sites[src_idx] == s) & (y[src_idx] == 1)], dtype=torch.long, device=DEVICE) for s in src_sites}
    site_m0 = {s: torch.tensor(src_idx[(sites[src_idx] == s) & (y[src_idx] == 0)], dtype=torch.long, device=DEVICE) for s in src_sites}

    # Precompute site-level contrast matrix for all points in union(src_idx, tgt_idx):
    # diff_s[s_idx, q_pos, b] = mean_{i in m1(s)} K_b(q, i) - mean_{i in m0(s)} K_b(q, i)
    all_q = np.concatenate([src_idx, tgt_idx])
    all_q_t = torch.tensor(all_q, dtype=torch.long, device=DEVICE)
    # Shape: (len(src_sites), len(all_q), 28)
    site_diff = {}
    for s in src_sites:
        m1, m0 = site_m1[s], site_m0[s]
        if len(m1) > 0 and len(m0) > 0:
            d1 = K28_GPU[:, all_q_t][:, :, m1].mean(dim=2)  # (28, Q)
            d0 = K28_GPU[:, all_q_t][:, :, m0].mean(dim=2)
            site_diff[s] = (d1 - d0).T.cpu().numpy()  # (Q, 28)

    n_src = len(src_idx)
    src_pos = {idx: pos for pos, idx in enumerate(src_idx)}
    fold_pos = [np.array([src_pos[i] for i in src_idx if sites[i] in site_folds[f]], dtype=np.int64) for f in range(5)]
    tgt_pos = np.arange(n_src, n_src + len(tgt_idx), dtype=np.int64)

    def eval_pair(con_sites, cal_sites, cal_p, qry_p):
        valid = [s for s in con_sites if s in site_diff]
        a_all = sum(site_diff[s] for s in valid) / float(len(valid))
        a_cal = a_all[cal_p]
        a_qry = a_all[qry_p]
        cal_s = sites[src_idx[cal_p]]
        cal_y = y[src_idx[cal_p]]
        ev_q = np.zeros((len(qry_p), 7), dtype=np.float64)
        for r in range(7):
            cols = NET_TO_COMBOS[r]
            ac = a_cal[:, cols]; aq = a_qry[:, cols]
            mu = ac.mean(axis=0, keepdims=True)
            sd = np.maximum(ac.std(axis=0, keepdims=True), 1e-6)
            ac_z = (ac - mu) / sd
            aq_z = (aq - mu) / sd
            mus, covs = {}, {}
            for cv in (0, 1):
                cs = [s for s in cal_sites if ((cal_s == s) & (cal_y == cv)).any()]
                mus[cv] = np.mean([ac_z[(cal_s == s) & (cal_y == cv)].mean(axis=0) for s in cs], axis=0)
                scovs = []
                for s in cs:
                    xs = ac_z[(cal_s == s) & (cal_y == cv)]
                    df = xs - mus[cv]
                    scovs.append((df.T @ df) / max(len(xs), 1))
                covs[cv] = np.mean(scovs, axis=0)
            cbar = 0.5 * (covs[0] + covs[1])
            err = {}
            for cv in (0, 1):
                st = 0.60 * cbar + 0.15 * covs[cv] + 0.25 * I7
                et = np.zeros(len(qry_p), dtype=np.float64)
                for sig in (0.5, 0.8):
                    alp = np.sqrt(1.0 - sig * sig)
                    A = np.linalg.inv((alp * alp) * st + (sig * sig) * I7)
                    b = (sig * alp) * ((aq_z - mus[cv]) @ A.T)
                    G = (sig * sig) * A
                    et += (np.sum(b * b, axis=1) + np.sum((G - I7) ** 2)) / 14.0
                err[cv] = et
            ev_q[:, r] = err[0] - err[1]
        return ev_q

    ev_src = np.zeros((n_src, 7), dtype=np.float64)
    for qf in range(5):
        acc = np.zeros((len(fold_pos[qf]), 7), dtype=np.float64)
        for cf in range(5):
            if cf == qf:
                continue
            con_s = [s for f in range(5) if f not in (qf, cf) for s in site_folds[f]]
            acc += eval_pair(con_s, site_folds[cf], fold_pos[cf], fold_pos[qf]) / 4.0
        ev_src[fold_pos[qf]] = acc

    ev_tgt = np.zeros((len(tgt_idx), 7), dtype=np.float64)
    for cf in range(5):
        con_s = [s for f in range(5) if f != cf for s in site_folds[f]]
        ev_tgt += eval_pair(con_s, site_folds[cf], fold_pos[cf], tgt_pos) / 5.0

    # Standardize strictly on src
    mu_e = ev_src.mean(axis=0, keepdims=True)
    sd_e = np.maximum(ev_src.std(axis=0, keepdims=True), 1e-4)
    ev_src = np.clip((ev_src - mu_e) / sd_e, -5.0, 5.0).astype(np.float32)
    ev_tgt = np.clip((ev_tgt - mu_e) / sd_e, -5.0, 5.0).astype(np.float32)
    return ev_src, ev_tgt


print("Building 120 unique inner 14-site SVD-1024 + 7-net evidence packs on RTX 5090...")
cnt = 0
for i, a in enumerate(UNIQUE_SITES):
    for j in range(i + 1, len(UNIQUE_SITES)):
        b = UNIQUE_SITES[j]
        out_f = os.path.join(INNER_DIR, f"pair_S{a:02d}_S{b:02d}.npz")
        if os.path.exists(out_f):
            cnt += 1
            continue
        src_idx = np.where((sites != a) & (sites != b))[0]
        tgt_both = np.where((sites == a) | (sites == b))[0]
        tr_t = torch.tensor(src_idx, dtype=torch.long, device=DEVICE)
        te_t = torch.tensor(tgt_both, dtype=torch.long, device=DEVICE)

        zs_tr, zs_te = [], []
        for vn in VIEW_NAMES:
            X = VIEWS_GPU[vn]
            X_tr, X_te = X[tr_t], X[te_t]
            mu = X_tr.mean(dim=0, keepdim=True)
            sd = X_tr.std(dim=0, unbiased=False, keepdim=True)
            sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)
            X_tr_s = (X_tr - mu) / sd
            X_te_s = (X_te - mu) / sd
            G = X_tr_s @ X_tr_s.T
            evals, U = torch.linalg.eigh(G)
            k_eff = min(D_FULL, len(src_idx) - 1)
            ev = torch.flip(evals, dims=[0])[:k_eff].clamp(min=1e-9)
            U_top = torch.flip(U, dims=[1])[:, :k_eff]
            s = torch.sqrt(ev)
            Z_tr = (U_top * s.unsqueeze(0))
            Z_te = (((X_te_s @ X_tr_s.T) @ U_top) / s.unsqueeze(0))
            if k_eff < D_FULL:
                pad_tr = torch.zeros((len(src_idx), D_FULL - k_eff), dtype=torch.float64, device=DEVICE)
                pad_te = torch.zeros((len(tgt_both), D_FULL - k_eff), dtype=torch.float64, device=DEVICE)
                Z_tr = torch.cat([Z_tr, pad_tr], dim=1)
                Z_te = torch.cat([Z_te, pad_te], dim=1)
            # Equal-energy RMS=1.0 strictly on src!
            rms = torch.sqrt(Z_tr.pow(2).mean()).clamp(min=1e-8)
            zs_tr.append((Z_tr / rms).float().cpu().numpy())
            zs_te.append((Z_te / rms).float().cpu().numpy())

        Z_src = np.stack(zs_tr, axis=1)
        Z_both = np.stack(zs_te, axis=1)
        e_src, e_both = compute_ev7_fast(src_idx, tgt_both)
        ma = (sites[tgt_both] == a)
        mb = (sites[tgt_both] == b)
        np.savez(
            out_f,
            Z_src=Z_src.astype(np.float16),  # float16 keeps exact 3-4 digits on RMS=1.0 & halves disk I/O!
            e_src=e_src, y_src=y[src_idx], sites_src=sites[src_idx], wf_src=wf_groups[src_idx],
            Z_tgt_a=Z_both[ma].astype(np.float16), e_tgt_a=e_both[ma], y_tgt_a=y[tgt_both[ma]], wf_tgt_a=wf_groups[tgt_both[ma]],
            Z_tgt_b=Z_both[mb].astype(np.float16), e_tgt_b=e_both[mb], y_tgt_b=y[tgt_both[mb]], wf_tgt_b=wf_groups[tgt_both[mb]],
        )
        cnt += 1
        if cnt % 20 == 0:
            print(f"  Built {cnt}/120 inner pairs ({time.time()-t0:.1f}s)")

print(f"ALL 120 inner pairs (240 pseudo-target tasks) done in {time.time()-t0:.1f}s!")
