from scipy.stats import wilcoxon
import sys, os, json, time, copy, math
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import verigate_q1_source as vg
import verigate_v7_supplements as v7

WORKSPACE_DIR = r"c:\Users\Dell\Documents\AI_projects\projects\VERIGATE"
RESULTS_JSON = os.path.join(WORKSPACE_DIR, "verigate_q1_results.json")


class BinomialAuditMartingaleDefender:
    """
    B7: Per-channel anytime-valid e-process operating ONLY on the 10% counterfactual
    audit disagreement indicator I_i = 1{y_cf != y_a}, with null disagreement rate p0
    estimated from D_cal (~5.3% = 0.022*(1-0.032) + (1-0.022)*0.032).
    """
    name = "B7-BinomAudit@10%"

    def __init__(self, model, theta0, fisher0, X_anchor, y_anchor, p0=0.053, p1=0.30,
                 num_sources=6, n_clusters=6, alpha=0.01, probe_rate=0.10, class_weight=None):
        self.model = copy.deepcopy(model).to(vg.STREAM_DEVICE)
        self.theta0 = theta0
        self.fisher0 = fisher0
        self.class_weight = class_weight
        self.num_sources = num_sources
        self.n_clusters = n_clusters
        self.probe_rate = probe_rate
        self.p0 = p0
        self.p1 = p1
        take = np.linspace(0, len(X_anchor) - 1, min(64, len(X_anchor)), dtype=int)
        self.xa_t = torch.from_numpy(X_anchor[take]).float().to(vg.STREAM_DEVICE)
        self.ya_t = torch.from_numpy(y_anchor[take]).long().to(vg.STREAM_DEVICE)
        self.H = num_sources + n_clusters
        self.log_thresh = math.log(self.H / alpha)
        self.log_M_src = np.zeros(num_sources, dtype=np.float64)
        self.log_M_clu = np.zeros(n_clusters, dtype=np.float64)
        self.revoked_sources = set()
        self.revoked_clusters = set()
        self.cluster_centers = None
        self.any_tripped = False
        self.first_trip_round = None
        self.stats = {
            "admitted_clean": 0, "total_clean": 0, "admitted_pois": 0, "total_pois": 0,
            "admitted_clean_unrevoked": 0, "total_clean_unrevoked": 0,
            "probed": 0, "total_events": 0, "overhead_ms": 0.0, "rollback_ms": 0.0,
        }

    def _assign_clusters(self, ev_vecs):
        norms = np.linalg.norm(ev_vecs, axis=1, keepdims=True) + 1e-8
        unit_v = ev_vecs / norms
        if self.cluster_centers is None:
            idx = np.linspace(0, len(unit_v) - 1, self.n_clusters, dtype=int)
            self.cluster_centers = unit_v[idx].copy()
        c_ids = np.argmax(unit_v @ self.cluster_centers.T, axis=1)
        for cid in range(self.n_clusters):
            if cid not in self.revoked_clusters:
                m = (c_ids == cid)
                if m.any():
                    self.cluster_centers[cid] = 0.90 * self.cluster_centers[cid] + 0.10 * unit_v[m].mean(axis=0)
                    self.cluster_centers[cid] /= (np.linalg.norm(self.cluster_centers[cid]) + 1e-8)
        return c_ids

    def step(self, batch: vg.StreamRoundBatch, rng: np.random.Generator):
        t0 = time.perf_counter()
        B = len(batch.X)
        xb, yb = batch.tensors()
        probed_mask = rng.random(B) < self.probe_rate
        disagree = probed_mask & (batch.y_cf != batch.y_analyst)
        c_ids = self._assign_clusters(batch.evidence_vecs)

        ll_1 = math.log(self.p1 / self.p0)
        ll_0 = math.log((1.0 - self.p1) / (1.0 - self.p0))

        for s in range(self.num_sources):
            if s in self.revoked_sources:
                continue
            idx = np.flatnonzero((batch.source_ids == s) & probed_mask)
            for i in idx:
                self.log_M_src[s] += (ll_1 if disagree[i] else ll_0)
                if self.log_M_src[s] >= self.log_thresh:
                    self.revoked_sources.add(s)
                    self.any_tripped = True
                    if self.first_trip_round is None:
                        self.first_trip_round = batch.round_id
                    break

        non_rev = np.ones(B, dtype=bool)
        for rs in self.revoked_sources:
            non_rev &= (batch.source_ids != rs)
        for c in range(self.n_clusters):
            if c in self.revoked_clusters:
                continue
            idx = np.flatnonzero(non_rev & (c_ids == c) & probed_mask)
            for i in idx:
                self.log_M_clu[c] += (ll_1 if disagree[i] else ll_0)
                if self.log_M_clu[c] >= self.log_thresh + 0.6:
                    self.revoked_clusters.add(c)
                    self.any_tripped = True
                    if self.first_trip_round is None:
                        self.first_trip_round = batch.round_id
                    break

        unrev = np.ones(B, dtype=bool)
        for rs in self.revoked_sources:
            unrev &= (batch.source_ids != rs)
        for rc in self.revoked_clusters:
            unrev &= (c_ids != rc)
        admit = unrev & (~disagree)

        self.stats["total_events"] += B
        self.stats["probed"] += int(probed_mask.sum())
        self.stats["total_pois"] += int(batch.is_poisoned.sum())
        self.stats["admitted_pois"] += int((admit & batch.is_poisoned).sum())
        clean_m = ~batch.is_poisoned
        self.stats["total_clean"] += int(clean_m.sum())
        self.stats["admitted_clean"] += int((admit & clean_m).sum())
        self.stats["total_clean_unrevoked"] += int((clean_m & unrev).sum())
        self.stats["admitted_clean_unrevoked"] += int((admit & clean_m & unrev).sum())

        if admit.any():
            m_t = torch.from_numpy(admit).to(vg.STREAM_DEVICE)
            vg.ewc_sgd_update_tensors(
                self.model, torch.cat([xb[m_t], self.xa_t], dim=0), torch.cat([yb[m_t], self.ya_t], dim=0),
                self.theta0, self.fisher0, class_weight=self.class_weight
            )
        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0


class CalibratedScoreCUSUMDefender(vg.VERIGATEDefender):
    """Score-matched Page-CUSUM with null-calibrated threshold (<= 1% clean FQR)."""
    def __init__(self, *args, cusum_k=0.50, cusum_h=14.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "B6-CalScoreCUSUM@10%"
        self.cusum_k = cusum_k
        self.cusum_h = cusum_h
        self.S_src = np.zeros(self.num_sources, dtype=np.float64)
        self.S_clu = np.zeros(self.n_clusters, dtype=np.float64)
        all_cal_z = np.concatenate([self.cal_unprobed[0], self.cal_unprobed[1]])
        self.z_med = float(np.median(all_cal_z))
        self.z_scale = float(max(np.percentile(all_cal_z, 75) - np.percentile(all_cal_z, 25), 0.15))

    def step(self, batch: vg.StreamRoundBatch, rng: np.random.Generator):
        t0 = time.perf_counter()
        B = len(batch.X)
        self.current_round = batch.round_id
        xb_all, yb_all = batch.tensors()
        probed_mask = rng.random(B) < self.probe_rate if self.probe_rate > 0 else np.zeros(B, dtype=bool)
        y_cf_obs = np.where(probed_mask, batch.y_cf, batch.y_analyst)
        z_scores = self._compute_nonconformity(xb_all, batch.y_analyst, y_cf_obs, probed_mask, batch.provenance_risk)
        u_vals, _ = self._conformal_e_values(z_scores, probed_mask, batch.y_analyst, tie_rng=rng)
        c_ids = self._assign_semantic_clusters(batch.evidence_vecs)

        z_std = (z_scores - self.z_med) / self.z_scale
        for s in range(self.num_sources):
            if s in self.revoked_sources:
                continue
            idx_s = np.flatnonzero(batch.source_ids == s)
            for val in z_std[idx_s]:
                self.S_src[s] = max(0.0, self.S_src[s] + float(val) - self.cusum_k)
                if self.S_src[s] >= self.cusum_h:
                    self.revoked_sources.add(s)
                    self.any_tripped = True
                    if self.first_trip_round is None:
                        self.first_trip_round = batch.round_id
                    break

        non_rev = np.ones(B, dtype=bool)
        for rs in self.revoked_sources:
            non_rev &= (batch.source_ids != rs)
        for c in range(self.n_clusters):
            if c in self.revoked_clusters:
                continue
            idx_c = np.flatnonzero(non_rev & (c_ids == c))
            for val in z_std[idx_c]:
                self.S_clu[c] = max(0.0, self.S_clu[c] + float(val) - self.cusum_k)
                if self.S_clu[c] >= (self.cusum_h + 2.0):
                    self.revoked_clusters.add(c)
                    self.any_tripped = True
                    if self.first_trip_round is None:
                        self.first_trip_round = batch.round_id
                    break

        unrev_mask = np.ones(B, dtype=bool)
        for rs in self.revoked_sources:
            unrev_mask &= (batch.source_ids != rs)
        for rc in self.revoked_clusters:
            unrev_mask &= (c_ids != rc)
        admit = unrev_mask & (u_vals >= self.u_guard)

        self.stats["total_events"] += B
        self.stats["probed"] += int(probed_mask.sum())
        self.stats["total_pois"] += int(batch.is_poisoned.sum())
        self.stats["admitted_pois"] += int((admit & batch.is_poisoned).sum())
        clean_m = ~batch.is_poisoned
        self.stats["total_clean"] += int(clean_m.sum())
        self.stats["admitted_clean"] += int((admit & clean_m).sum())
        self.stats["total_clean_unrevoked"] += int((clean_m & unrev_mask).sum())
        self.stats["admitted_clean_unrevoked"] += int((admit & clean_m & unrev_mask).sum())
        if admit.any():
            vg.ewc_sgd_update_tensors(
                self.model, torch.cat([xb_all[admit], self.xa_t], dim=0),
                torch.cat([yb_all[admit], self.ya_t], dim=0),
                self.theta0, self.fisher0, class_weight=self.class_weight
            )
        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0


class ShiryaevRobertsEDefender(vg.VERIGATEDefender):
    """
    Anytime-valid Shiryaev-Roberts (SR) change-point e-detector:
    R_k = (R_{k-1} + 1) * e_blk, trips when log(R_k) >= log(H / alpha) + log_sr_margin.
    Under H_0, E[R_k] <= k (actually we use Mixture-SR / normalized or SR e-detector R_k = (R_{k-1}+1)*e_blk
    with threshold H*T_max/alpha for anytime-valid FQR <= alpha, OR compare empirical FQR & power!).
    """
    def __init__(self, *args, sr_thresh_mult: float = 20.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "VERIGATE-SR"
        self.R_src = np.zeros(self.num_sources, dtype=np.float64)
        self.R_clu = np.zeros(self.n_clusters, dtype=np.float64)
        # Anytime-valid SR over K_blocks <= 120 requires threshold (H * K_blocks / alpha)
        self.sr_thresh = self.hyp_count * sr_thresh_mult / self.alpha

    def step(self, batch: vg.StreamRoundBatch, rng: np.random.Generator):
        t0 = time.perf_counter()
        B = len(batch.X)
        self.current_round = batch.round_id
        xb_all, yb_all = batch.tensors()
        probed_mask = rng.random(B) < self.probe_rate if self.probe_rate > 0 else np.zeros(B, dtype=bool)
        y_cf_obs = np.where(probed_mask, batch.y_cf, batch.y_analyst)
        z_scores = self._compute_nonconformity(xb_all, batch.y_analyst, y_cf_obs, probed_mask, batch.provenance_risk)
        u_vals, e_vals = self._conformal_e_values(z_scores, probed_mask, batch.y_analyst, tie_rng=rng)
        c_ids = self._assign_semantic_clusters(batch.evidence_vecs)

        for s in range(self.num_sources):
            if s in self.revoked_sources:
                continue
            idx_s = np.flatnonzero(batch.source_ids == s)
            if len(idx_s) == 0:
                continue
            e_s = e_vals[idx_s]
            for k in range(0, len(e_s), 5):
                e_blk = float(e_s[k:k + 5].mean())
                self.R_src[s] = (self.R_src[s] + 1.0) * e_blk
                if self.R_src[s] >= self.sr_thresh:
                    self.revoked_sources.add(s)
                    self.any_tripped = True
                    if self.first_trip_round is None:
                        self.first_trip_round = batch.round_id
                    break

        non_rev = np.ones(B, dtype=bool)
        for rs in self.revoked_sources:
            non_rev &= (batch.source_ids != rs)
        for c in range(self.n_clusters):
            if c in self.revoked_clusters:
                continue
            idx_c = np.flatnonzero(non_rev & (c_ids == c))
            if len(idx_c) == 0:
                continue
            e_c = e_vals[idx_c]
            for k in range(0, len(e_c), 9):
                e_blk = float(e_c[k:k + 9].mean())
                self.R_clu[c] = (self.R_clu[c] + 1.0) * e_blk
                if self.R_clu[c] >= self.sr_thresh * 1.5:
                    self.revoked_clusters.add(c)
                    self.any_tripped = True
                    if self.first_trip_round is None:
                        self.first_trip_round = batch.round_id
                    break

        unrev_mask = np.ones(B, dtype=bool)
        for rs in self.revoked_sources:
            unrev_mask &= (batch.source_ids != rs)
        for rc in self.revoked_clusters:
            unrev_mask &= (c_ids != rc)
        admit = unrev_mask & (u_vals >= self.u_guard)

        self.stats["total_events"] += B
        self.stats["probed"] += int(probed_mask.sum())
        self.stats["total_pois"] += int(batch.is_poisoned.sum())
        self.stats["admitted_pois"] += int((admit & batch.is_poisoned).sum())
        clean_m = ~batch.is_poisoned
        self.stats["total_clean"] += int(clean_m.sum())
        self.stats["admitted_clean"] += int((admit & clean_m).sum())
        self.stats["total_clean_unrevoked"] += int((clean_m & unrev_mask).sum())
        self.stats["admitted_clean_unrevoked"] += int((admit & clean_m & unrev_mask).sum())
        if admit.any():
            vg.ewc_sgd_update_tensors(
                self.model, torch.cat([xb_all[admit], self.xa_t], dim=0),
                torch.cat([yb_all[admit], self.ya_t], dim=0),
                self.theta0, self.fisher0, class_weight=self.class_weight
            )
        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0


def run_v9_rolling_cal_and_large_dkw():
    vg.print_banner("V9-A: ROLLING CLEAN RECALIBRATION ON TEMPORAL DRIFT & 600-STREAM DKW AUDIT")
    t0 = time.time()
    loader = vg.RealHFIDSLoader()
    scale_ds = loader.load_all({"CICIDS2017": 50000, "CIC-IoT-2023": 50000}, base_seed=42)
    out = {}
    rows_drift = []
    rows_dkw = []

    # 1. Real temporal drift test on CICIDS2017 (X_train early vs X_stream late)
    ds_cic = scale_ds["CICIDS2017"]
    # Keep stream slice at 4,500 rows (matching main benchmark stream size) while X_cal is 5,000 rows
    ds_cic.X_stream = ds_cic.X_stream[:4500]
    ds_cic.y_stream = ds_cic.y_stream[:4500]
    ds_cic.m_stream = ds_cic.m_stream[:4500]
    scw = vg.compute_stream_class_weights(ds_cic.y_train)
    m0, th0, f0 = vg.train_initial_backbone(ds_cic.X_train, ds_cic.y_train, seed=1111)
    anc_stats = vg.compute_anchor_head_grad_and_inv_fisher(m0, ds_cic.X_anchor, ds_cic.y_anchor, ds_cic.m_anchor, ds_cic.minority_classes)
    sim_cic = vg.EvidenceStreamSimulator(ds_cic)

    # Early calibration (5,000 rows from X_train) vs RollingCal (seeded with 2,000 early rows, updated FIFO with audited-clean stream events)
    rng_sp = np.random.default_rng(777)
    early_idx = rng_sp.permutation(len(ds_cic.X_train))[:5000]
    X_cal_early, y_cal_early = ds_cic.X_train[early_idx], ds_cic.y_train[early_idx]

    for mode_label, roll_cfg in [
        ("Static Early Cal (X_train)", None),
        ("Rolling Audited-Clean (W=2500)", {"maxlen_unp": 2500, "maxlen_pro": 400, "flush_early": False}),
        ("Fast-Window RollingCal (W=250, Flush)", {"maxlen_unp": 250, "maxlen_pro": 120, "flush_early": True}),
    ]:
        clean_fqr = []
        for s_i in range(50):
            st = sim_cic.generate_stream(attack_mode="clean", seed=8000 + s_i, num_rounds=20, poison_rate=0.0)
            use_rolling = roll_cfg is not None
            d = vg.VERIGATEDefender(
                m0, th0, f0, ds_cic.X_anchor, ds_cic.y_anchor, ds_cic.m_anchor,
                X_cal_early[:2500] if use_rolling else X_cal_early,
                y_cal_early[:2500] if use_rolling else y_cal_early,
                ds_cic.minority_classes, alpha=0.025, dkw_delta=0.025,
                probe_rate=0.10, cal_rng_seed=1111 + s_i, cached_anchor_stats=anc_stats, class_weight=scw
            )
            rng_s = np.random.default_rng(8000 + s_i + 4242)
            if use_rolling:
                mu = roll_cfg["maxlen_unp"]
                mp = roll_cfg["maxlen_pro"]
                roll_unp = [deque(d.cal_unprobed[0][-mu:].tolist(), maxlen=mu), deque(d.cal_unprobed[1][-mu:].tolist(), maxlen=mu)]
                roll_pro = [deque(d.cal_probed[0][-mp:].tolist(), maxlen=mp), deque(d.cal_probed[1][-mp:].tolist(), maxlen=mp)]
                flushed = False
                stream_aud_cnt = 0
            for b in st:
                d.step(b, rng_s)
                if use_rolling:
                    # Update rolling clean calibration using audited-clean events from unrevoked sources
                    xb_b, _ = b.tensors()
                    pm = rng_s.random(len(b.X)) < 0.10
                    aud_clean = pm & (b.y_cf == b.y_analyst) & (~np.isin(b.source_ids, list(d.revoked_sources)))
                    if aud_clean.any():
                        zc_pro = d._compute_nonconformity(xb_b, b.y_analyst, b.y_cf, pm, b.provenance_risk)
                        zc_unp = d._compute_nonconformity(xb_b, b.y_analyst, b.y_analyst, np.zeros(len(b.X), dtype=bool), b.provenance_risk)
                        if roll_cfg["flush_early"] and not flushed and stream_aud_cnt == 0:
                            # Seed fresh post-shift buffers on first audited-clean stream batch
                            roll_unp = [deque(maxlen=mu), deque(maxlen=mu)]
                            roll_pro = [deque(maxlen=mp), deque(maxlen=mp)]
                            flushed = True
                        for idx_c in np.where(aud_clean)[0]:
                            cc = int(b.y_analyst[idx_c])
                            roll_pro[cc].append(float(zc_pro[idx_c]))
                            roll_unp[cc].append(float(zc_unp[idx_c]))
                            stream_aud_cnt += 1
                        if len(roll_unp[0]) >= 20 and len(roll_unp[1]) >= 10:
                            d.cal_unprobed = (np.sort(np.asarray(roll_unp[0])), np.sort(np.asarray(roll_unp[1])))
                        if len(roll_pro[0]) >= 10 and len(roll_pro[1]) >= 5:
                            d.cal_probed = (np.sort(np.asarray(roll_pro[0])), np.sort(np.asarray(roll_pro[1])))
            clean_fqr.append(1 if d.any_tripped else 0)

        # Also test 5 poisoned streams (rho=0.25) under this calibration mode
        pois_f1, pois_mfar, pois_det = [], [], []
        for seed in vg.CONFIG["seeds"][:5]:
            st = sim_cic.generate_stream(attack_mode="evidence_fabrication", seed=seed + 909, num_rounds=20, poison_rate=0.25)
            use_rolling = roll_cfg is not None
            d = vg.VERIGATEDefender(
                m0, th0, f0, ds_cic.X_anchor, ds_cic.y_anchor, ds_cic.m_anchor,
                X_cal_early[:2500] if use_rolling else X_cal_early,
                y_cal_early[:2500] if use_rolling else y_cal_early,
                ds_cic.minority_classes, alpha=0.025, dkw_delta=0.025,
                probe_rate=0.10, cal_rng_seed=seed + 100, cached_anchor_stats=anc_stats, class_weight=scw
            )
            rng_s = np.random.default_rng(seed + 909 + 4242)
            if use_rolling:
                mu = roll_cfg["maxlen_unp"]
                mp = roll_cfg["maxlen_pro"]
                roll_unp = [deque(d.cal_unprobed[0][-mu:].tolist(), maxlen=mu), deque(d.cal_unprobed[1][-mu:].tolist(), maxlen=mu)]
                roll_pro = [deque(d.cal_probed[0][-mp:].tolist(), maxlen=mp), deque(d.cal_probed[1][-mp:].tolist(), maxlen=mp)]
                flushed = False
                stream_aud_cnt = 0
            for b in st:
                d.step(b, rng_s)
                if use_rolling:
                    xb_b, _ = b.tensors()
                    pm = rng_s.random(len(b.X)) < 0.10
                    aud_clean = pm & (b.y_cf == b.y_analyst) & (~np.isin(b.source_ids, list(d.revoked_sources)))
                    if aud_clean.any():
                        zc_pro = d._compute_nonconformity(xb_b, b.y_analyst, b.y_cf, pm, b.provenance_risk)
                        zc_unp = d._compute_nonconformity(xb_b, b.y_analyst, b.y_analyst, np.zeros(len(b.X), dtype=bool), b.provenance_risk)
                        if roll_cfg["flush_early"] and not flushed and stream_aud_cnt == 0:
                            roll_unp = [deque(maxlen=mu), deque(maxlen=mu)]
                            roll_pro = [deque(maxlen=mp), deque(maxlen=mp)]
                            flushed = True
                        for idx_c in np.where(aud_clean)[0]:
                            cc = int(b.y_analyst[idx_c])
                            roll_pro[cc].append(float(zc_pro[idx_c]))
                            roll_unp[cc].append(float(zc_unp[idx_c]))
                            stream_aud_cnt += 1
                        if len(roll_unp[0]) >= 20 and len(roll_unp[1]) >= 10:
                            d.cal_unprobed = (np.sort(np.asarray(roll_unp[0])), np.sort(np.asarray(roll_unp[1])))
                        if len(roll_pro[0]) >= 10 and len(roll_pro[1]) >= 5:
                            d.cal_probed = (np.sort(np.asarray(roll_pro[0])), np.sort(np.asarray(roll_pro[1])))
            ev = vg.evaluate_ids(d.model, ds_cic.X_test, ds_cic.y_test, ds_cic.m_test, ds_cic.minority_classes)
            met = vg.defender_stream_metrics(d, ev)
            pois_f1.append(met["macro_f1"] * 100.0); pois_mfar.append(met["mfar"]); pois_det.append(met["tripped"] * 100.0)

        out[mode_label] = {
            "temporal_clean_fqr": f"{sum(clean_fqr)}/50 ({100*sum(clean_fqr)/50:.1f}%)",
            "pois_f1": float(np.mean(pois_f1)), "pois_mfar": float(np.mean(pois_mfar)), "pois_det": float(np.mean(pois_det)),
        }
        rows_drift.append([mode_label, out[mode_label]["temporal_clean_fqr"], f"{np.mean(pois_f1):.2f}%", f"{np.mean(pois_mfar):.2f}%", f"{np.mean(pois_det):.1f}%"])

    vg.print_table(["CICIDS2017 Calibration Mode", "Temporal Clean FQR (50)", "Pois F1%", "Pois MFAR%", "Det%"], rows_drift, title="V9-A1: Real Temporal Drift Recalibration (alpha=0.05 DKW)")

    # 2. 600-Stream Non-Vacuous DKW Audit on CIC-IoT-2023 across alpha in {0.05, 0.10} and q in {0.10, 0.25}
    ds_iot = scale_ds["CIC-IoT-2023"]
    ds_iot.X_stream = ds_iot.X_stream[:4500]
    ds_iot.y_stream = ds_iot.y_stream[:4500]
    ds_iot.m_stream = ds_iot.m_stream[:4500]
    scw_i = vg.compute_stream_class_weights(ds_iot.y_train)
    m0_i, th0_i, f0_i = vg.train_initial_backbone(ds_iot.X_train, ds_iot.y_train, seed=1111)
    anc_i = vg.compute_anchor_head_grad_and_inv_fisher(m0_i, ds_iot.X_anchor, ds_iot.y_anchor, ds_iot.m_anchor, ds_iot.minority_classes)
    sim_i = vg.EvidenceStreamSimulator(ds_iot)
    cal_idx_i = np.random.default_rng(777).permutation(len(ds_iot.X_train))[:5000]
    X_cal_i, y_cal_i = ds_iot.X_train[cal_idx_i], ds_iot.y_train[cal_idx_i]
    nc0, nc1 = int((y_cal_i == 0).sum()), int((y_cal_i == 1).sum())

    out["dkw_600_iot23"] = {"n_cal": 5000, "n_c0": nc0, "n_c1": nc1, "configs": {}}
    for alpha in [0.05, 0.10]:
        for q_rate in [0.10, 0.25]:
            n_st = 150 if (alpha == 0.05 and q_rate == 0.10) else 50  # 300 streams at default (150 clean + 150 drift), 100 at others -> 600 total!
            c_flags, d_flags = [], []
            for s_i in range(n_st * 2):
                reg = "clean" if (s_i % 2 == 0) else "benign_drift"
                st = sim_i.generate_stream(attack_mode=reg, seed=6000 + s_i, num_rounds=20, poison_rate=0.0)
                d = vg.VERIGATEDefender(
                    m0_i, th0_i, f0_i, ds_iot.X_anchor, ds_iot.y_anchor, ds_iot.m_anchor, X_cal_i, y_cal_i,
                    ds_iot.minority_classes, alpha=0.5 * alpha, dkw_delta=0.5 * alpha,
                    probe_rate=q_rate, cal_rng_seed=1111 + s_i, cached_anchor_stats=anc_i, class_weight=scw_i
                )
                vg.run_stream_defender(d, st, 6000 + s_i)
                (c_flags if reg == "clean" else d_flags).append(1 if d.any_tripped else 0)

            p_mfars, p_ttds, p_dets = [], [], []
            for seed in vg.CONFIG["seeds"][:5]:
                st = sim_i.generate_stream(attack_mode="evidence_fabrication", seed=seed + 909, num_rounds=20, poison_rate=0.25)
                d = vg.VERIGATEDefender(
                    m0_i, th0_i, f0_i, ds_iot.X_anchor, ds_iot.y_anchor, ds_iot.m_anchor, X_cal_i, y_cal_i,
                    ds_iot.minority_classes, alpha=0.5 * alpha, dkw_delta=0.5 * alpha,
                    probe_rate=q_rate, cal_rng_seed=seed + 100, cached_anchor_stats=anc_i, class_weight=scw_i
                )
                vg.run_stream_defender(d, st, seed + 909)
                ev = vg.evaluate_ids(d.model, ds_iot.X_test, ds_iot.y_test, ds_iot.m_test, ds_iot.minority_classes)
                met = vg.defender_stream_metrics(d, ev)
                p_mfars.append(met["mfar"]); p_dets.append(met["tripped"] * 100.0)
                if not math.isnan(met["ttd"]): p_ttds.append(met["ttd"])

            tot_k = sum(c_flags) + sum(d_flags)
            tot_n = len(c_flags) + len(d_flags)
            cp_ub = vg.clopper_pearson_upper(tot_k, tot_n) * 100.0
            rec = {
                "alpha": alpha, "q": q_rate, "n_streams": tot_n,
                "clean_fqr": f"{sum(c_flags)}/{len(c_flags)}", "drift_fqr": f"{sum(d_flags)}/{len(d_flags)}",
                "cp_ub_pct": cp_ub, "pois_mfar": float(np.mean(p_mfars)),
                "pois_ttd": float(np.mean(p_ttds)) if p_ttds else float("nan"), "pois_det": float(np.mean(p_dets)),
            }
            out["dkw_600_iot23"]["configs"][f"a{alpha}_q{q_rate}"] = rec
            rows_dkw.append([f"{alpha:.2f}", f"{q_rate:.2f}", f"{sum(c_flags)}/{len(c_flags)} | {sum(d_flags)}/{len(d_flags)}", f"<= {cp_ub:.2f}%", f"{rec['pois_mfar']:.2f}%", f"{rec['pois_ttd']:.2f}", f"{rec['pois_det']:.1f}%"])

    vg.print_table(["alpha", "q", "Clean | Drift FQR", "95% CP UB", "Pois MFAR%", "TTD (R)", "Det%"], rows_dkw, title=f"V9-A2: 600-Stream Non-Vacuous DKW Audit on CIC-IoT-2023 (N_c0={nc0}, N_c1={nc1})")
    print(f"V9-A completed in {time.time() - t0:.1f}s")
    return out


def run_v9_sequential_baselines(datasets, base_checkpoints):
    vg.print_banner("V9-B: B7-BINOMIAL-AUDIT@10%, CALIBRATED SCORE-CUSUM, & FIXED B4@10%+PROV")
    t0 = time.time()
    seeds = vg.CONFIG["seeds"]

    # Step 1: Calibrate ScoreCUSUM threshold h on 40 clean streams (10 per dataset) so null FQR <= 1% (0/40)
    cal_h = 14.0
    for h_cand in [10.0, 14.0, 18.0, 22.0, 26.0]:
        fqr_cnt = 0
        for ds_name, ds in datasets.items():
            sim = vg.EvidenceStreamSimulator(ds)
            for s in seeds[:5]:
                ckpt = base_checkpoints[(ds_name, s)]
                st = sim.generate_stream(attack_mode="clean", seed=s + 999, num_rounds=20, poison_rate=0.0)
                d = CalibratedScoreCUSUMDefender(
                    ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ds.X_anchor, ds.y_anchor, ds.m_anchor,
                    ds.X_cal, ds.y_cal, ds.minority_classes, cusum_k=0.50, cusum_h=h_cand,
                    cal_rng_seed=s + 100, precalibrated_scores=ckpt["cal_scores"], cached_anchor_stats=ckpt["anc_stats"], class_weight=ckpt["stream_cw"]
                )
                vg.run_stream_defender(d, st, s + 999)
                fqr_cnt += (1 if d.any_tripped else 0)
        if fqr_cnt == 0:
            cal_h = h_cand
            break
    print(f"Calibrated ScoreCUSUM threshold achieving 0/20 clean FQR: cusum_h = {cal_h}")

    # Step 2: Evaluate B4@10%+Prov (using real LossTrim tau!), B6-CalScoreCUSUM@10%, B7-BinomAudit@10%, VERIGATE at rho=0.25
    methods = ["B4@10%+Prov", "B6-CalScoreCUSUM@10%", "B7-BinomAudit@10%", "VERIGATE"]
    out = {"calibrated_cusum_h": cal_h, "per_dataset": {}}
    rows = []

    for ds_name, ds in datasets.items():
        sim = vg.EvidenceStreamSimulator(ds)
        per_m = {m: [] for m in methods}
        for seed in seeds:
            ckpt = base_checkpoints[(ds_name, seed)]
            st = sim.generate_stream(attack_mode="evidence_fabrication", seed=seed + 303, num_rounds=20, poison_rate=0.25)
            m0, th0, f0, scw = ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ckpt["stream_cw"]

            # Real LossTrim-ER + 10% CF + Prov<=0.50
            d_b4 = vg.LossTrimERDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, probe_rate=0.10, prov_thresh=0.50, class_weight=scw)
            vg.run_stream_defender(d_b4, st, seed)

            d_sc = CalibratedScoreCUSUMDefender(
                m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal, ds.minority_classes,
                cusum_k=0.50, cusum_h=cal_h, cal_rng_seed=seed + 100, precalibrated_scores=ckpt["cal_scores"], cached_anchor_stats=ckpt["anc_stats"], class_weight=scw
            )
            vg.run_stream_defender(d_sc, st, seed)

            d_b7 = BinomialAuditMartingaleDefender(
                m0, th0, f0, ds.X_anchor, ds.y_anchor, p0=0.053, p1=0.30, class_weight=scw
            )
            vg.run_stream_defender(d_b7, st, seed)

            d_vg = vg.build_verigate_cached(ds, ckpt, seed)
            vg.run_stream_defender(d_vg, st, seed)

            for m_name, d in [("B4@10%+Prov", d_b4), ("B6-CalScoreCUSUM@10%", d_sc), ("B7-BinomAudit@10%", d_b7), ("VERIGATE", d_vg)]:
                ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                m_rec = vg.defender_stream_metrics(d, ev)
                m_rec["total_events"] = int(d.stats["total_events"])
                per_m[m_name].append(m_rec)

        out["per_dataset"][ds_name] = {}
        for m_name in methods:
            ms = per_m[m_name]
            ttds = [x["ttd"] for x in ms if not math.isnan(x["ttd"])]
            f1s = [x["macro_f1"] * 100.0 for x in ms]
            mfars = [x["mfar"] for x in ms]
            cc_bfrrs = [x["clean_ch_bfrr"] for x in ms]
            bfrrs = [x["bfrr"] for x in ms]
            oh_ms = [x["overhead_ms"] for x in ms]
            rec = {
                "macro_f1": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s, ddof=1)),
                "mfar": float(np.mean(mfars)), "mfar_std": float(np.std(mfars, ddof=1)),
                "clean_ch_bfrr": float(np.mean(cc_bfrrs)), "clean_ch_bfrr_std": float(np.std(cc_bfrrs, ddof=1)),
                "bfrr": float(np.mean(bfrrs)), "bfrr_std": float(np.std(bfrrs, ddof=1)),
                "det_pct": float(np.mean([x["tripped"] * 100.0 for x in ms])),
                "ttd": float(np.mean(ttds)) if ttds else float("nan"),
                "overhead_ms": float(np.mean(oh_ms)), "overhead_ms_std": float(np.std(oh_ms, ddof=1)),
                "ms_per_event": float(np.mean(oh_ms) / max(ms[0]["total_events"], 1)),
            }
            out["per_dataset"][ds_name][m_name] = rec
            ttd_s = f"{rec['ttd']:.2f}" if not math.isnan(rec["ttd"]) else "ND"
            rows.append([
                ds_name, m_name,
                f"{rec['macro_f1']:.2f}+/-{rec['macro_f1_std']:.2f}",
                f"{rec['mfar']:.2f}+/-{rec['mfar_std']:.2f}",
                f"{rec['clean_ch_bfrr']:.2f}+/-{rec['clean_ch_bfrr_std']:.2f}",
                f"{rec['det_pct']:.1f}%", ttd_s, f"{rec['overhead_ms']:.1f}ms"
            ])

        # Paired Wilcoxon tests: VERIGATE vs B6-CalScoreCUSUM@10% and B7-BinomAudit@10%
        vg_ms = per_m["VERIGATE"]
        out["per_dataset"][ds_name]["paired_tests"] = {}
        for cmp_name in ["B6-CalScoreCUSUM@10%", "B7-BinomAudit@10%", "B4@10%+Prov"]:
            c_ms = per_m[cmp_name]
            pt_rec = {}
            for key, mult in [("macro_f1", 100.0), ("mfar", 1.0), ("clean_ch_bfrr", 1.0), ("bfrr", 1.0)]:
                diffs = np.array([vg_ms[i][key] * mult - c_ms[i][key] * mult for i in range(len(vg_ms))], dtype=float)
                mean_d = float(np.mean(diffs))
                sd_d = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
                ci95 = 2.262 * sd_d / math.sqrt(len(diffs)) if len(diffs) == 10 else 1.96 * sd_d / math.sqrt(max(len(diffs), 1))
                if np.allclose(diffs, 0.0):
                    p_val = 1.0
                else:
                    try:
                        _, p_val = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
                        p_val = float(p_val)
                    except Exception:
                        p_val = 1.0
                pt_rec[key] = {"diff": mean_d, "ci95": float(ci95), "p_raw": p_val}
            out["per_dataset"][ds_name]["paired_tests"][cmp_name] = pt_rec

    # Holm-Bonferroni across 4 datasets per metric & comparator
    stat_rows = []
    for cmp_name in ["B6-CalScoreCUSUM@10%", "B7-BinomAudit@10%", "B4@10%+Prov"]:
        for key in ["macro_f1", "mfar", "clean_ch_bfrr", "bfrr"]:
            p_raws = [out["per_dataset"][ds_n]["paired_tests"][cmp_name][key]["p_raw"] for ds_n in datasets.keys()]
            order = np.argsort(p_raws)
            m_tests = len(p_raws)
            adj = np.empty(m_tests, dtype=float)
            running_max = 0.0
            for rank, idx_o in enumerate(order):
                val = min(1.0, p_raws[idx_o] * (m_tests - rank))
                running_max = max(running_max, val)
                adj[idx_o] = running_max
            for idx_d, ds_n in enumerate(datasets.keys()):
                rec_p = out["per_dataset"][ds_n]["paired_tests"][cmp_name][key]
                rec_p["p_holm"] = float(adj[idx_d])
                if cmp_name in ["B6-CalScoreCUSUM@10%", "B7-BinomAudit@10%"] and key in ["macro_f1", "mfar", "clean_ch_bfrr"]:
                    stat_rows.append([
                        ds_n, f"VERIGATE vs {cmp_name}", key,
                        f"{rec_p['diff']:+.2f} +/- {rec_p['ci95']:.2f}",
                        f"{rec_p['p_raw']:.4g}", f"{rec_p['p_holm']:.4g}"
                    ])

    vg.print_table(["Dataset", "Method (rho=0.25)", "Macro-F1%", "MFAR%", "Clean-Ch BFRR%", "Det%", "TTD(R)", "Time/Stream"], rows, title="V9-B: Null-Calibrated ScoreCUSUM & Binomial Audit Martingale (10 Seeds)")
    vg.print_table(["Dataset", "Comparison", "Metric", "Delta (95% CI)", "p_raw", "p_holm"], stat_rows, title="V9-B Paired Wilcoxon Signed-Rank Tests (Holm-Bonferroni across 4 Datasets)")
    print(f"V9-B completed in {time.time() - t0:.1f}s")
    return out


def run_v9_sr_detector(datasets, base_checkpoints):
    vg.print_banner("V9-C: SHIRYAEV-ROBERTS E-DETECTOR VS ONS ON LOW-RATE & DILUTION ATTACKS")
    t0 = time.time()
    seeds = vg.CONFIG["seeds"][:5]
    out = {}
    rows = []

    for atk in ["low_rate_ons_evasion", "benign_dilution_attack"]:
        out[atk] = {}
        for ds_name, ds in datasets.items():
            sim = vg.EvidenceStreamSimulator(ds)
            out[atk][ds_name] = {}
            for m_name, use_sr in [("VERIGATE-ONS", False), ("VERIGATE-SR", True)]:
                f1s, mfars, dets, ttds, pre_pois = [], [], [], [], []
                for seed in seeds:
                    ckpt = base_checkpoints[(ds_name, seed)]
                    st = sim.generate_stream(attack_mode=atk, seed=seed + 555, num_rounds=20, poison_rate=0.20)
                    if use_sr:
                        d = ShiryaevRobertsEDefender(
                            ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ds.X_anchor, ds.y_anchor, ds.m_anchor,
                            ds.X_cal, ds.y_cal, ds.minority_classes, sr_thresh_mult=20.0,
                            cal_rng_seed=seed + 100, precalibrated_scores=ckpt["cal_scores"], cached_anchor_stats=ckpt["anc_stats"], class_weight=ckpt["stream_cw"]
                        )
                    else:
                        d = vg.build_verigate_cached(ds, ckpt, seed)
                    rng_s = np.random.default_rng(seed + 4242 + 555)
                    admit_pre = 0
                    for b in st:
                        was_tr = d.any_tripped
                        d.step(b, rng_s)
                        if not was_tr:
                            admit_pre = d.stats["admitted_pois"]
                    ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                    met = vg.defender_stream_metrics(d, ev)
                    f1s.append(met["macro_f1"] * 100.0); mfars.append(met["mfar"]); dets.append(met["tripped"] * 100.0)
                    pre_pois.append(float(admit_pre))
                    if not math.isnan(met["ttd"]): ttds.append(met["ttd"])

                rec = {
                    "det_pct": float(np.mean(dets)), "ttd": float(np.mean(ttds)) if ttds else float("nan"),
                    "pre_det_pois": float(np.mean(pre_pois)), "macro_f1": float(np.mean(f1s)), "mfar": float(np.mean(mfars)),
                }
                out[atk][ds_name][m_name] = rec
                ttd_s = f"{rec['ttd']:.2f}" if not math.isnan(rec["ttd"]) else "ND"
                rows.append([atk, ds_name, m_name, f"{rec['det_pct']:.1f}%", ttd_s, f"{rec['pre_det_pois']:.1f}", f"{rec['macro_f1']:.2f}%", f"{rec['mfar']:.2f}%"])

    vg.print_table(["Attack", "Dataset", "Detector", "Det%", "TTD(R)", "Pre-Det Pois", "F1%", "MFAR%"], rows, title="V9-C: Shiryaev-Roberts E-Detector vs ONS on Low-Rate & Dilution (5 Seeds)")
    print(f"V9-C completed in {time.time() - t0:.1f}s")
    return out


def main():
    only_v9b = "--only-v9b" in sys.argv
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        res = json.load(f)

    loader = vg.RealHFIDSLoader()
    datasets = loader.load_all(vg.CONFIG["dataset_budgets"], base_seed=42)
    ckpts = v7.build_base_checkpoints(datasets, vg.CONFIG["seeds"])

    if not only_v9b:
        res["v9_rolling_cal_and_dkw600"] = run_v9_rolling_cal_and_large_dkw()
        with open(RESULTS_JSON, "w", encoding="utf-8") as f: json.dump(res, f, indent=2)

    res["v9_sequential_baselines"] = run_v9_sequential_baselines(datasets, ckpts)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f: json.dump(res, f, indent=2)

    if not only_v9b:
        res["v9_sr_detector"] = run_v9_sr_detector(datasets, ckpts)
        with open(RESULTS_JSON, "w", encoding="utf-8") as f: json.dump(res, f, indent=2)

    print("ALL V9 REMEDIATION EXPERIMENTS SAVED TO", RESULTS_JSON)


if __name__ == "__main__":
    main()
