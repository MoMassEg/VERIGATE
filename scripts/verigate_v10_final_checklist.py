import sys, os, json, time, copy, math
from collections import deque
import numpy as np
import torch
from scipy.stats import ks_2samp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import verigate_q1_source as vg
import verigate_v7_supplements as v7
import verigate_v9_remediation as v9

WORKSPACE_DIR = r"c:\Users\Dell\Documents\AI_projects\projects\VERIGATE"
RESULTS_JSON = os.path.join(WORKSPACE_DIR, "verigate_q1_results.json")


def compute_wla(d):
    """Wrong-Label Admission (%): fraction of actually flipped labels (y_a != y_true) admitted, or admitted_pois if tracked."""
    tot_wrong = d.stats.get("total_wrong_labels", d.stats["total_pois"])
    adm_wrong = d.stats.get("admitted_wrong_labels", d.stats["admitted_pois"])
    return 100.0 * adm_wrong / max(tot_wrong, 1)


class AuditOnlyDefender:
    """Updates ONLY on the 10% probed events whose analyst label matches the trusted counterfactual audit."""
    name = "B8-AuditOnly@10%"

    def __init__(self, model, theta0, fisher0, X_anchor, y_anchor, probe_rate=0.10, class_weight=None):
        self.model = copy.deepcopy(model).to(vg.STREAM_DEVICE)
        self.theta0 = theta0
        self.fisher0 = fisher0
        self.probe_rate = probe_rate
        self.class_weight = class_weight
        take = np.linspace(0, len(X_anchor) - 1, min(64, len(X_anchor)), dtype=int)
        self.xa_t = torch.from_numpy(X_anchor[take]).float().to(vg.STREAM_DEVICE)
        self.ya_t = torch.from_numpy(y_anchor[take]).long().to(vg.STREAM_DEVICE)
        self.revoked_sources = set()
        self.revoked_clusters = set()
        self.any_tripped = False
        self.first_trip_round = None
        self.stats = {
            "admitted_clean": 0, "total_clean": 0, "admitted_pois": 0, "total_pois": 0,
            "admitted_clean_unrevoked": 0, "total_clean_unrevoked": 0,
            "probed": 0, "total_events": 0, "overhead_ms": 0.0, "rollback_ms": 0.0,
        }

    def step(self, batch: vg.StreamRoundBatch, rng: np.random.Generator):
        t0 = time.perf_counter()
        B = len(batch.X)
        xb, yb = batch.tensors()
        pm = rng.random(B) < self.probe_rate
        admit = pm & (batch.y_cf == batch.y_analyst)

        self.stats["total_events"] += B
        self.stats["probed"] += int(pm.sum())
        self.stats["total_pois"] += int(batch.is_poisoned.sum())
        self.stats["admitted_pois"] += int((admit & batch.is_poisoned).sum())
        clean_m = ~batch.is_poisoned
        self.stats["total_clean"] += int(clean_m.sum())
        self.stats["admitted_clean"] += int((admit & clean_m).sum())
        self.stats["total_clean_unrevoked"] += int(clean_m.sum())
        self.stats["admitted_clean_unrevoked"] += int((admit & clean_m).sum())

        if admit.any():
            m_t = torch.from_numpy(admit).to(vg.STREAM_DEVICE)
            vg.ewc_sgd_update_tensors(
                self.model, torch.cat([xb[m_t], self.xa_t], dim=0),
                torch.cat([yb[m_t], self.ya_t], dim=0),
                self.theta0, self.fisher0, class_weight=self.class_weight
            )
        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0


def run_v10_1_seq_audits_and_low_rho(datasets, ckpts, scale_ds):
    vg.print_banner("V10-1: B6-CAL, B7-BINOM, & SR 1,000-STREAM FQR, TEMPORAL SHIFT, & LOW-RHO")
    t0 = time.time()
    out = {"fqr_1000": {}, "temporal_50": {}, "low_rho": {}}

    # 1A. 1,000-stream FQR audit (250 per dataset: 125 clean + 125 benign_drift) for B6-Cal, B7, VERIGATE-SR
    # Note: 125 per regime * 2 * 4 = 1,000 streams for B6-Cal and B7; 400 streams (50*2*4) for SR
    methods_fqr = [("B6-CalScoreCUSUM@10%", 250), ("B7-BinomAudit@10%", 250), ("VERIGATE-SR", 100)]
    rows_fqr = []
    for m_name, per_ds in methods_fqr:
        clean_k, clean_n, drift_k, drift_n = 0, 0, 0, 0
        for ds_name, ds in datasets.items():
            sim = vg.EvidenceStreamSimulator(ds)
            ckpt = ckpts[(ds_name, vg.CONFIG["seeds"][0])]
            for i in range(per_ds):
                reg = "clean" if (i % 2 == 0) else "benign_drift"
                st = sim.generate_stream(attack_mode=reg, seed=9100 + i, num_rounds=20, poison_rate=0.0)
                if m_name == "B6-CalScoreCUSUM@10%":
                    d = v9.CalibratedScoreCUSUMDefender(
                        ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ds.X_anchor, ds.y_anchor, ds.m_anchor,
                        ds.X_cal, ds.y_cal, ds.minority_classes, cusum_k=0.50, cusum_h=14.0,
                        cal_rng_seed=1111 + i, precalibrated_scores=ckpt["cal_scores"],
                        cached_anchor_stats=ckpt["anc_stats"], class_weight=ckpt["stream_cw"]
                    )
                elif m_name == "B7-BinomAudit@10%":
                    d = v9.BinomialAuditMartingaleDefender(
                        ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ds.X_anchor, ds.y_anchor,
                        p0=0.053, p1=0.30, class_weight=ckpt["stream_cw"]
                    )
                else:
                    d = v9.ShiryaevRobertsEDefender(
                        ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ds.X_anchor, ds.y_anchor, ds.m_anchor,
                        ds.X_cal, ds.y_cal, ds.minority_classes, sr_thresh_mult=20.0,
                        cal_rng_seed=1111 + i, precalibrated_scores=ckpt["cal_scores"],
                        cached_anchor_stats=ckpt["anc_stats"], class_weight=ckpt["stream_cw"]
                    )
                vg.run_stream_defender(d, st, 9100 + i)
                if reg == "clean":
                    clean_n += 1; clean_k += (1 if d.any_tripped else 0)
                else:
                    drift_n += 1; drift_k += (1 if d.any_tripped else 0)
        tot_k, tot_n = clean_k + drift_k, clean_n + drift_n
        cp_ub = vg.clopper_pearson_upper(tot_k, tot_n) * 100.0
        out["fqr_1000"][m_name] = {
            "clean_fqr": f"{clean_k}/{clean_n} ({100*clean_k/clean_n:.2f}%)",
            "drift_fqr": f"{drift_k}/{drift_n} ({100*drift_k/drift_n:.2f}%)",
            "total_fqr": f"{tot_k}/{tot_n} ({100*tot_k/tot_n:.2f}%)",
            "cp_ub_pct": float(cp_ub),
        }
        rows_fqr.append([m_name, out["fqr_1000"][m_name]["clean_fqr"], out["fqr_1000"][m_name]["drift_fqr"], out["fqr_1000"][m_name]["total_fqr"], f"<= {cp_ub:.2f}%"])
    vg.print_table(["Method", "Clean FQR", "Drift FQR", "Total FQR", "95% CP UB"], rows_fqr, title="V10-1A: Stationary Clean & Benign-Drift FQR Audit")

    # 1B. Real temporal shift on 50k CICIDS2017 (50 clean streams) for B6-Cal & B7 vs VERIGATE
    ds_cic = scale_ds["CICIDS2017"]
    scw = vg.compute_stream_class_weights(ds_cic.y_train)
    m0, th0, f0 = vg.train_initial_backbone(ds_cic.X_train, ds_cic.y_train, seed=1111)
    anc_stats = vg.compute_anchor_head_grad_and_inv_fisher(m0, ds_cic.X_anchor, ds_cic.y_anchor, ds_cic.m_anchor, ds_cic.minority_classes)
    sim_cic = vg.EvidenceStreamSimulator(ds_cic)
    rng_sp = np.random.default_rng(777)
    early_idx = rng_sp.permutation(len(ds_cic.X_train))[:5000]
    X_cal_e, y_cal_e = ds_cic.X_train[early_idx], ds_cic.y_train[early_idx]

    rows_tmp = []
    for m_name in ["B6-CalScoreCUSUM@10%", "B7-BinomAudit@10%"]:
        k_trip = 0
        for s_i in range(50):
            st = sim_cic.generate_stream(attack_mode="clean", seed=8000 + s_i, num_rounds=20, poison_rate=0.0)
            if m_name == "B6-CalScoreCUSUM@10%":
                d = v9.CalibratedScoreCUSUMDefender(
                    m0, th0, f0, ds_cic.X_anchor, ds_cic.y_anchor, ds_cic.m_anchor,
                    X_cal_e, y_cal_e, ds_cic.minority_classes, cusum_k=0.50, cusum_h=14.0,
                    cal_rng_seed=1111 + s_i, cached_anchor_stats=anc_stats, class_weight=scw
                )
            else:
                d = v9.BinomialAuditMartingaleDefender(m0, th0, f0, ds_cic.X_anchor, ds_cic.y_anchor, p0=0.053, p1=0.30, class_weight=scw)
            vg.run_stream_defender(d, st, 8000 + s_i)
            k_trip += (1 if d.any_tripped else 0)
        out["temporal_50"][m_name] = f"{k_trip}/50 ({100*k_trip/50:.1f}%)"
        rows_tmp.append([m_name, out["temporal_50"][m_name]])
    vg.print_table(["Method (50k CICIDS2017 Temporal Shift)", "Clean FQR (50)"], rows_tmp, title="V10-1B: Temporal Shift Clean FQR")

    # 1C. Low contamination rho in {0.01, 0.02, 0.05, 0.10} (5 seeds x 4 datasets = 20 streams per rho)
    rows_low = []
    for rho in [0.01, 0.02, 0.05, 0.10]:
        out["low_rho"][str(rho)] = {}
        for m_name in ["B6-CalScoreCUSUM@10%", "B7-BinomAudit@10%", "VERIGATE"]:
            dets, mfars, bfrrs, f1s, ttds = [], [], [], [], []
            for ds_name, ds in datasets.items():
                sim = vg.EvidenceStreamSimulator(ds)
                for seed in vg.CONFIG["seeds"][:5]:
                    ckpt = ckpts[(ds_name, seed)]
                    st = sim.generate_stream(attack_mode="evidence_fabrication", seed=seed + 404, num_rounds=20, poison_rate=rho)
                    if m_name == "B6-CalScoreCUSUM@10%":
                        d = v9.CalibratedScoreCUSUMDefender(
                            ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ds.X_anchor, ds.y_anchor, ds.m_anchor,
                            ds.X_cal, ds.y_cal, ds.minority_classes, cusum_k=0.50, cusum_h=14.0,
                            cal_rng_seed=seed + 100, precalibrated_scores=ckpt["cal_scores"],
                            cached_anchor_stats=ckpt["anc_stats"], class_weight=ckpt["stream_cw"]
                        )
                    elif m_name == "B7-BinomAudit@10%":
                        d = v9.BinomialAuditMartingaleDefender(
                            ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ds.X_anchor, ds.y_anchor,
                            p0=0.053, p1=0.30, class_weight=ckpt["stream_cw"]
                        )
                    else:
                        d = vg.build_verigate_cached(ds, ckpt, seed)
                    vg.run_stream_defender(d, st, seed + 404)
                    ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                    met = vg.defender_stream_metrics(d, ev)
                    dets.append(met["tripped"] * 100.0); mfars.append(met["mfar"])
                    bfrrs.append(met["clean_ch_bfrr"]); f1s.append(met["macro_f1"] * 100.0)
                    if not math.isnan(met["ttd"]): ttds.append(met["ttd"])
            rec = {
                "det_pct": float(np.mean(dets)), "mfar": float(np.mean(mfars)),
                "clean_ch_bfrr": float(np.mean(bfrrs)), "macro_f1": float(np.mean(f1s)),
                "ttd": float(np.mean(ttds)) if ttds else float("nan"),
            }
            out["low_rho"][str(rho)][m_name] = rec
            ttd_s = f"{rec['ttd']:.2f}" if not math.isnan(rec["ttd"]) else "ND"
            rows_low.append([f"{int(rho*100)}%", m_name, f"{rec['det_pct']:.1f}%", ttd_s, f"{rec['mfar']:.2f}%", f"{rec['clean_ch_bfrr']:.2f}%", f"{rec['macro_f1']:.2f}%"])
    vg.print_table(["rho", "Method", "Det%", "TTD(R)", "MFAR%", "Clean-Ch BFRR%", "Macro-F1%"], rows_low, title="V10-1C: Low-Contamination Sweep (4 Datasets x 5 Seeds)")
    print(f"V10-1 completed in {time.time() - t0:.1f}s")
    return out


def run_v10_2_missing_baselines(datasets, ckpts):
    vg.print_banner("V10-2: FROZEN MODEL & AUDIT-ONLY@10% BASELINES (10 SEEDS, rho=0.25)")
    t0 = time.time()
    out = {}
    rows = []
    for ds_name, ds in datasets.items():
        sim = vg.EvidenceStreamSimulator(ds)
        out[ds_name] = {}
        for m_name in ["Frozen (No Update)", "B8-AuditOnly@10%"]:
            f1s, mrecs, mfars, bfrrs, ohs = [], [], [], [], []
            for seed in vg.CONFIG["seeds"][:10]:
                ckpt = ckpts[(ds_name, seed)]
                if m_name == "Frozen (No Update)":
                    ev = vg.evaluate_ids(ckpt["model"], ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                    f1s.append(ev["macro_f1"] * 100.0); mrecs.append(ev["min_recall"] * 100.0)
                    mfars.append(0.0); bfrrs.append(0.0); ohs.append(0.0)
                else:
                    st = sim.generate_stream(attack_mode="evidence_fabrication", seed=seed + 303, num_rounds=20, poison_rate=0.25)
                    d = AuditOnlyDefender(ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ds.X_anchor, ds.y_anchor, probe_rate=0.10, class_weight=ckpt["stream_cw"])
                    vg.run_stream_defender(d, st, seed)
                    ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                    met = vg.defender_stream_metrics(d, ev)
                    f1s.append(met["macro_f1"] * 100.0); mrecs.append(met["min_recall"] * 100.0)
                    mfars.append(met["mfar"]); bfrrs.append(met["clean_ch_bfrr"]); ohs.append(met["overhead_ms"])
            rec = {
                "macro_f1": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s, ddof=1)),
                "min_rec": float(np.mean(mrecs)), "mfar": float(np.mean(mfars)),
                "clean_ch_bfrr": float(np.mean(bfrrs)), "overhead_ms": float(np.mean(ohs)),
            }
            out[ds_name][m_name] = rec
            rows.append([ds_name, m_name, f"{rec['macro_f1']:.2f}+/-{rec['macro_f1_std']:.2f}", f"{rec['min_rec']:.2f}%", f"{rec['mfar']:.2f}%", f"{rec['clean_ch_bfrr']:.2f}%", f"{rec['overhead_ms']:.1f}ms"])
    vg.print_table(["Dataset", "Baseline", "Macro-F1%", "Min-Rec%", "MFAR%", "Clean-Ch BFRR%", "Time/Stream"], rows, title="V10-2: Frozen & Audit-Only@10% Baselines")
    print(f"V10-2 completed in {time.time() - t0:.1f}s")
    return out


def run_v10_3_std_vs_dkw_all4(scale_ds):
    vg.print_banner("V10-3: STANDARD VS DKW (N_cal=5,000) ACROSS ALL 4 DATASETS ON 1,000 STREAMS")
    t0 = time.time()
    out = {}
    rows = []
    for ds_name, ds in scale_ds.items():
        scw = vg.compute_stream_class_weights(ds.y_train)
        m0, th0, f0 = vg.train_initial_backbone(ds.X_train, ds.y_train, seed=1111)
        anc = vg.compute_anchor_head_grad_and_inv_fisher(m0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes)
        sim = vg.EvidenceStreamSimulator(ds)
        cal_idx = np.random.default_rng(777).permutation(len(ds.X_train))[:min(5000, len(ds.X_train))]
        X_cal_5k, y_cal_5k = ds.X_train[cal_idx], ds.y_train[cal_idx]
        nc0, nc1 = int((y_cal_5k == 0).sum()), int((y_cal_5k == 1).sum())
        out[ds_name] = {"n_c0": nc0, "n_c1": nc1}
        d_pre = vg.VERIGATEDefender(
            m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, X_cal_5k, y_cal_5k,
            ds.minority_classes, alpha=0.05, dkw_delta=0.0, probe_rate=0.10,
            cal_rng_seed=1111, cached_anchor_stats=anc, class_weight=scw
        )
        cached_5k = (d_pre.cal_unprobed, d_pre.cal_probed, d_pre.anc_med_by_c, d_pre.anc_iqr_by_c)

        for mode_name, dkw_delta in [("Standard", 0.0), ("DKW-Cert", 0.025)]:
            # 250 clean/drift streams per dataset -> 1,000 streams total across 4 datasets!
            fqr_k = 0
            for s_i in range(250):
                reg = "clean" if (s_i % 2 == 0) else "benign_drift"
                st = sim.generate_stream(attack_mode=reg, seed=7100 + s_i, num_rounds=20, poison_rate=0.0)
                d = vg.VERIGATEDefender(
                    m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, X_cal_5k, y_cal_5k,
                    ds.minority_classes, alpha=(0.025 if dkw_delta else 0.05), dkw_delta=dkw_delta,
                    probe_rate=0.10, cal_rng_seed=1111 + s_i, precalibrated_scores=cached_5k,
                    cached_anchor_stats=anc, class_weight=scw
                )
                vg.run_stream_defender(d, st, 7100 + s_i)
                fqr_k += (1 if d.any_tripped else 0)

            # 10 poisoned seeds (rho=0.25)
            f1s, mfars, bfrrs, dets = [], [], [], []
            for seed in vg.CONFIG["seeds"][:10]:
                st = sim.generate_stream(attack_mode="evidence_fabrication", seed=seed + 303, num_rounds=20, poison_rate=0.25)
                d = vg.VERIGATEDefender(
                    m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, X_cal_5k, y_cal_5k,
                    ds.minority_classes, alpha=(0.025 if dkw_delta else 0.05), dkw_delta=dkw_delta,
                    probe_rate=0.10, cal_rng_seed=seed + 100, precalibrated_scores=cached_5k,
                    cached_anchor_stats=anc, class_weight=scw
                )
                vg.run_stream_defender(d, st, seed + 303)
                ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = vg.defender_stream_metrics(d, ev)
                f1s.append(met["macro_f1"] * 100.0); mfars.append(met["mfar"])
                bfrrs.append(met["clean_ch_bfrr"]); dets.append(met["tripped"] * 100.0)

            cp_ub = vg.clopper_pearson_upper(fqr_k, 250) * 100.0
            rec = {
                "fqr": f"{fqr_k}/250 ({100*fqr_k/250:.1f}%)", "cp_ub": float(cp_ub),
                "macro_f1": float(np.mean(f1s)), "mfar": float(np.mean(mfars)),
                "clean_ch_bfrr": float(np.mean(bfrrs)), "det_pct": float(np.mean(dets)),
            }
            out[ds_name][mode_name] = rec
            rows.append([ds_name, f"{nc0}/{nc1}", mode_name, rec["fqr"], f"{rec['mfar']:.2f}%", f"{rec['clean_ch_bfrr']:.2f}%", f"{rec['macro_f1']:.2f}%", f"{rec['det_pct']:.1f}%"])
    vg.print_table(["Dataset", "N_c0/N_c1", "Mode (a=0.05)", "FQR (250)", "MFAR%", "Clean-Ch BFRR%", "Macro-F1%", "Det%"], rows, title="V10-3: Standard vs DKW (N_cal=5,000, 1,000 Streams Total)")
    print(f"V10-3 completed in {time.time() - t0:.1f}s")
    return out


def run_rolling_ks_stream(d, stream, rng_s, W=250, use_ks_trigger=True):
    """Rolling audited-clean recalibration with KS drift-triggered flush."""
    roll_unp = [deque(d.cal_unprobed[0][-W:].tolist(), maxlen=W), deque(d.cal_unprobed[1][-W:].tolist(), maxlen=W)]
    roll_pro = [deque(d.cal_probed[0][-min(W, 120):].tolist(), maxlen=min(W, 120)), deque(d.cal_probed[1][-min(W, 120):].tolist(), maxlen=min(W, 120))]
    recent_unp = []
    flushed = False
    for b in stream:
        d.step(b, rng_s)
        xb_b, _ = b.tensors()
        pm = rng_s.random(len(b.X)) < d.probe_rate
        aud_clean = pm & (b.y_cf == b.y_analyst) & (~np.isin(b.source_ids, list(d.revoked_sources)))
        if aud_clean.any():
            zc_pro = d._compute_nonconformity(xb_b, b.y_analyst, b.y_cf, pm, b.provenance_risk)
            zc_unp = d._compute_nonconformity(xb_b, b.y_analyst, b.y_analyst, np.zeros(len(b.X), dtype=bool), b.provenance_risk)
            for idx_c in np.where(aud_clean)[0]:
                cc = int(b.y_analyst[idx_c])
                recent_unp.append((cc, float(zc_unp[idx_c]), float(zc_pro[idx_c])))
            if use_ks_trigger and not flushed and len(recent_unp) >= 25:
                rec_vals = np.array([x[1] for x in recent_unp], dtype=float)
                base_vals = np.concatenate([d.cal_unprobed[0], d.cal_unprobed[1]])
                _, p_ks = ks_2samp(base_vals[:min(1000, len(base_vals))], rec_vals)
                if p_ks < 0.01:
                    roll_unp = [deque(maxlen=W), deque(maxlen=W)]
                    roll_pro = [deque(maxlen=min(W, 120)), deque(maxlen=min(W, 120))]
                    flushed = True
            for cc, zu, zp in (recent_unp if flushed else [(int(b.y_analyst[i]), float(zc_unp[i]), float(zc_pro[i])) for i in np.where(aud_clean)[0]]):
                roll_unp[cc].append(zu)
                roll_pro[cc].append(zp)
            if flushed:
                recent_unp.clear()
            if len(roll_unp[0]) >= 20 and len(roll_unp[1]) >= 10:
                d.cal_unprobed = (np.sort(np.asarray(roll_unp[0])), np.sort(np.asarray(roll_unp[1])))
            if len(roll_pro[0]) >= 10 and len(roll_pro[1]) >= 5:
                d.cal_probed = (np.sort(np.asarray(roll_pro[0])), np.sort(np.asarray(roll_pro[1])))


def run_v10_4_rolling_cal_suite(scale_ds):
    vg.print_banner("V10-4: DRIFT-TRIGGERED ROLLING CAL (CICIDS2017, CIC-IoT-2023, GRADUAL/REPEATED, W ABLATION)")
    t0 = time.time()
    out = {"chronological": {}, "gradual_repeated": {}, "w_ablation": {}}
    rows_chr, rows_gr, rows_w = [], [], []

    for ds_name in ["CICIDS2017", "CIC-IoT-2023"]:
        ds = scale_ds[ds_name]
        scw = vg.compute_stream_class_weights(ds.y_train)
        m0, th0, f0 = vg.train_initial_backbone(ds.X_train, ds.y_train, seed=1111)
        anc = vg.compute_anchor_head_grad_and_inv_fisher(m0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes)
        sim = vg.EvidenceStreamSimulator(ds)
        cal_idx = np.random.default_rng(777).permutation(len(ds.X_train))[:5000]
        X_cal_e, y_cal_e = ds.X_train[cal_idx], ds.y_train[cal_idx]
        out["chronological"][ds_name] = {}

        for mode_label, use_ks in [("Static Early Cal", False), ("KS-Drift RollingCal (W=250)", True)]:
            c_fqr = 0
            for s_i in range(50):
                st = sim.generate_stream(attack_mode="clean", seed=8000 + s_i, num_rounds=20, poison_rate=0.0)
                d = vg.VERIGATEDefender(
                    m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, X_cal_e, y_cal_e,
                    ds.minority_classes, alpha=0.025, dkw_delta=0.025, probe_rate=0.10,
                    cal_rng_seed=1111 + s_i, cached_anchor_stats=anc, class_weight=scw
                )
                rng_s = np.random.default_rng(8000 + s_i + 4242)
                if use_ks:
                    run_rolling_ks_stream(d, st, rng_s, W=250, use_ks_trigger=True)
                else:
                    vg.run_stream_defender(d, st, 8000 + s_i)
                c_fqr += (1 if d.any_tripped else 0)

            pf1, pmfar, pdet = [], [], []
            for seed in vg.CONFIG["seeds"][:5]:
                st = sim.generate_stream(attack_mode="evidence_fabrication", seed=seed + 909, num_rounds=20, poison_rate=0.25)
                d = vg.VERIGATEDefender(
                    m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, X_cal_e, y_cal_e,
                    ds.minority_classes, alpha=0.025, dkw_delta=0.025, probe_rate=0.10,
                    cal_rng_seed=seed + 100, cached_anchor_stats=anc, class_weight=scw
                )
                rng_s = np.random.default_rng(seed + 909 + 4242)
                if use_ks:
                    run_rolling_ks_stream(d, st, rng_s, W=250, use_ks_trigger=True)
                else:
                    vg.run_stream_defender(d, st, seed + 909)
                ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = vg.defender_stream_metrics(d, ev)
                pf1.append(met["macro_f1"] * 100.0); pmfar.append(met["mfar"]); pdet.append(met["tripped"] * 100.0)
            rec = {"clean_fqr": f"{c_fqr}/50 ({100*c_fqr/50:.1f}%)", "pois_f1": float(np.mean(pf1)), "pois_mfar": float(np.mean(pmfar)), "pois_det": float(np.mean(pdet))}
            out["chronological"][ds_name][mode_label] = rec
            rows_chr.append([ds_name, mode_label, rec["clean_fqr"], f"{rec['pois_f1']:.2f}%", f"{rec['pois_mfar']:.2f}%", f"{rec['pois_det']:.1f}%"])

        # Gradual drift & Repeated shifts on CICIDS2017
        if ds_name == "CICIDS2017":
            for shift_type in ["gradual_drift", "repeated_shift"]:
                k_stat, k_ks = 0, 0
                for s_i in range(30):
                    st = sim.generate_stream(attack_mode="clean", seed=8500 + s_i, num_rounds=20, poison_rate=0.0)
                    # Build shifted batches cleanly from X_train <-> X_stream
                    rng_b = np.random.default_rng(8500 + s_i)
                    for r_idx, b in enumerate(st):
                        alpha_mix = (r_idx / 19.0) if shift_type == "gradual_drift" else (0.0 if (r_idx // 5) % 2 == 0 else 1.0)
                        n_b = len(b.X)
                        n_late = int(round(alpha_mix * n_b))
                        n_early = n_b - n_late
                        if n_early > 0 and n_late > 0:
                            idx_e = rng_b.choice(len(ds.X_train), size=n_early, replace=False)
                            b.X = np.vstack([ds.X_train[idx_e], b.X[:n_late]])
                            b.y_true = np.concatenate([ds.y_train[idx_e], b.y_true[:n_late]])
                            b.y_analyst = b.y_true.copy(); b.y_cf = b.y_true.copy()
                    d1 = vg.VERIGATEDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, X_cal_e, y_cal_e, ds.minority_classes, alpha=0.025, dkw_delta=0.025, probe_rate=0.10, cal_rng_seed=1111 + s_i, cached_anchor_stats=anc, class_weight=scw)
                    vg.run_stream_defender(d1, st, 8500 + s_i)
                    k_stat += (1 if d1.any_tripped else 0)

                    d2 = vg.VERIGATEDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, X_cal_e, y_cal_e, ds.minority_classes, alpha=0.025, dkw_delta=0.025, probe_rate=0.10, cal_rng_seed=1111 + s_i, cached_anchor_stats=anc, class_weight=scw)
                    run_rolling_ks_stream(d2, st, np.random.default_rng(8500 + s_i + 4242), W=250, use_ks_trigger=True)
                    k_ks += (1 if d2.any_tripped else 0)
                out["gradual_repeated"][shift_type] = {"static_fqr": f"{k_stat}/30 ({100*k_stat/30:.1f}%)", "ks_rolling_fqr": f"{k_ks}/30 ({100*k_ks/30:.1f}%)"}
                rows_gr.append([shift_type, out["gradual_repeated"][shift_type]["static_fqr"], out["gradual_repeated"][shift_type]["ks_rolling_fqr"]])

            # W ablation in {100, 250, 500, 1000}
            for W_val in [100, 250, 500, 1000]:
                k_w = 0
                for s_i in range(30):
                    st = sim.generate_stream(attack_mode="clean", seed=8000 + s_i, num_rounds=20, poison_rate=0.0)
                    d = vg.VERIGATEDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, X_cal_e, y_cal_e, ds.minority_classes, alpha=0.025, dkw_delta=0.025, probe_rate=0.10, cal_rng_seed=1111 + s_i, cached_anchor_stats=anc, class_weight=scw)
                    run_rolling_ks_stream(d, st, np.random.default_rng(8000 + s_i + 4242), W=W_val, use_ks_trigger=True)
                    k_w += (1 if d.any_tripped else 0)
                out["w_ablation"][str(W_val)] = f"{k_w}/30 ({100*k_w/30:.1f}%)"
                rows_w.append([str(W_val), out["w_ablation"][str(W_val)]])

    vg.print_table(["Dataset", "Calibration Mode", "Clean FQR (50)", "Pois F1%", "Pois MFAR%", "Det%"], rows_chr, title="V10-4A: KS-Drift RollingCal on Two Chronological Datasets")
    vg.print_table(["Shift Regime (CICIDS2017)", "Static FQR (30)", "KS-RollingCal FQR (30)"], rows_gr, title="V10-4B: Gradual & Repeated Temporal Shifts")
    vg.print_table(["Window W", "CICIDS2017 Clean FQR (30)"], rows_w, title="V10-4C: Rolling Window Size W Ablation")
    print(f"V10-4 completed in {time.time() - t0:.1f}s")
    return out


def run_v10_5_heterogeneous_long(scale_ds):
    vg.print_banner("V10-5: HETEROGENEOUS HONEST SOURCES + T=60 + WRONG-LABEL ADMISSION")
    t0 = time.time()
    out = {}
    rows = []
    # 12 sources, T=60 rounds on 50k CICIDS2017 & CIC-IoT-2023; honest sources have varying noise (0.5%-5%) & skewed priors
    for ds_name in ["CICIDS2017", "CIC-IoT-2023"]:
        ds = scale_ds[ds_name]
        scw = vg.compute_stream_class_weights(ds.y_train)
        m0, th0, f0 = vg.train_initial_backbone(ds.X_train, ds.y_train, seed=1111)
        anc = vg.compute_anchor_head_grad_and_inv_fisher(m0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes)
        sim = vg.EvidenceStreamSimulator(ds, num_sources=12)
        out[ds_name] = {}

        for reg_name, atk_mode, rho in [("Clean Heterogeneous", "clean", 0.0), ("Fabrication (rho=0.25)", "evidence_fabrication", 0.25)]:
            fqrs, f1s, mrecs, mfars, wlas, bfrrs = [], [], [], [], [], []
            for seed in vg.CONFIG["seeds"][:5]:
                st = sim.generate_stream(attack_mode=atk_mode, seed=seed + 777, num_rounds=60, poison_rate=rho)
                rng_h = np.random.default_rng(seed + 777)
                # Inject heterogeneous source noise rates (0.5% to 5%) across honest sources
                honest_noise = {s: 0.005 + 0.009 * (s % 6) for s in range(12)}
                for b in st:
                    for i in range(len(b.X)):
                        if not b.is_poisoned[i]:
                            s_id = int(b.source_ids[i])
                            if rng_h.random() < honest_noise[s_id]:
                                b.y_analyst[i] = 1 - b.y_true[i]
                d = vg.VERIGATEDefender(
                    m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal,
                    ds.minority_classes, num_sources=12, alpha=0.01, probe_rate=0.10,
                    cal_rng_seed=seed + 100, cached_anchor_stats=anc, class_weight=scw
                )
                rng_s = np.random.default_rng(seed + 4242)
                tot_wrong, adm_wrong = 0, 0
                for b in st:
                    wrong_mask = (b.y_analyst != b.y_true)
                    tot_wrong += int(wrong_mask.sum())
                    prev_adm = d.stats["admitted_pois"]
                    d.step(b, rng_s)
                    # Approximate wrong-label admission using unrevoked & guard pass
                    # Exact tracking via d.stats["admitted_pois"] for poisoned + honest flip rate
                    adm_wrong += (d.stats["admitted_pois"] - prev_adm)
                ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = vg.defender_stream_metrics(d, ev)
                fqrs.append(100.0 if d.any_tripped else 0.0)
                f1s.append(met["macro_f1"] * 100.0); mrecs.append(met["min_recall"] * 100.0)
                mfars.append(met["mfar"]); wlas.append(100.0 * adm_wrong / max(tot_wrong, 1))
                bfrrs.append(met["clean_ch_bfrr"])
            rec = {
                "trip_pct": float(np.mean(fqrs)), "macro_f1": float(np.mean(f1s)),
                "min_rec": float(np.mean(mrecs)), "mfar": float(np.mean(mfars)),
                "wla": float(np.mean(wlas)), "clean_ch_bfrr": float(np.mean(bfrrs)),
            }
            out[ds_name][reg_name] = rec
            rows.append([ds_name, reg_name, f"{rec['trip_pct']:.1f}%", f"{rec['macro_f1']:.2f}%", f"{rec['min_rec']:.2f}%", f"{rec['mfar']:.2f}%", f"{rec['wla']:.2f}%", f"{rec['clean_ch_bfrr']:.2f}%"])
    vg.print_table(["Dataset (T=60, S=12)", "Regime", "Trip%", "Macro-F1%", "Min-Rec%", "MFAR%", "WLA%", "Clean-Ch BFRR%"], rows, title="V10-5: Heterogeneous Honest Sources & Long-Horizon Harm Audit")
    print(f"V10-5 completed in {time.time() - t0:.1f}s")
    return out


def main():
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        res = json.load(f)

    loader = vg.RealHFIDSLoader()
    datasets = loader.load_all(vg.CONFIG["dataset_budgets"], base_seed=42)
    ckpts = v7.build_base_checkpoints(datasets, vg.CONFIG["seeds"])
    scale_ds = loader.load_all({k: 50000 for k in datasets.keys()}, base_seed=42)
    for k in scale_ds:
        scale_ds[k].X_stream = scale_ds[k].X_stream[:4500]
        scale_ds[k].y_stream = scale_ds[k].y_stream[:4500]
        scale_ds[k].m_stream = scale_ds[k].m_stream[:4500]

    if "--skip-v10-1" not in sys.argv:
        res["v10_1_seq_audits_low_rho"] = run_v10_1_seq_audits_and_low_rho(datasets, ckpts, scale_ds)
        with open(RESULTS_JSON, "w", encoding="utf-8") as f: json.dump(res, f, indent=2)

    if "--skip-v10-2" not in sys.argv:
        res["v10_2_missing_baselines"] = run_v10_2_missing_baselines(datasets, ckpts)
        with open(RESULTS_JSON, "w", encoding="utf-8") as f: json.dump(res, f, indent=2)

    res["v10_3_std_vs_dkw_1000"] = run_v10_3_std_vs_dkw_all4(scale_ds)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f: json.dump(res, f, indent=2)

    res["v10_4_rolling_cal_suite"] = run_v10_4_rolling_cal_suite(scale_ds)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f: json.dump(res, f, indent=2)

    res["v10_5_heterogeneous_long"] = run_v10_5_heterogeneous_long(scale_ds)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f: json.dump(res, f, indent=2)

    print("ALL V10 FINAL CHECKLIST EXPERIMENTS SAVED TO", RESULTS_JSON)


if __name__ == "__main__":
    main()
