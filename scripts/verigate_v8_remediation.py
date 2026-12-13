import sys, os, json, time, copy, math
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

SCRATCH_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRATCH_DIR not in sys.path:
    sys.path.insert(0, SCRATCH_DIR)

import verigate_q1_source as vg
import verigate_v7_supplements as v7

RESULTS_JSON = r"c:\Users\Dell\Documents\AI_projects\projects\VERIGATE\verigate_q1_results.json"


class ScoreMatchedCUSUMDefender(vg.VERIGATEDefender):
    """
    Exact ablation of VERIGATE replacing ONLY the predictable ONS e-value martingale
    with a classical Page-CUSUM detector operating on the EXACT same composite
    nonconformity score z_i, same u_i >= u_guard gate, same 10% probing, and same H=S+K channels.
    """
    def __init__(self, *args, cusum_k: float = 0.35, cusum_h: float = 6.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "B6-ScoreCUSUM@10%"
        self.cusum_k = cusum_k
        self.cusum_h = cusum_h
        self.S_src = np.zeros(self.num_sources, dtype=np.float64)
        self.S_clu = np.zeros(self.n_clusters, dtype=np.float64)
        # Standardized clean baseline median/MAD for z_i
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

        # Page-CUSUM on standardized z_i
        z_std = (z_scores - self.z_med) / self.z_scale
        for s in range(self.num_sources):
            if s in self.revoked_sources:
                continue
            idx_s = np.flatnonzero(batch.source_ids == s)
            if len(idx_s) == 0:
                continue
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
            if len(idx_c) == 0:
                continue
            for val in z_std[idx_c]:
                self.S_clu[c] = max(0.0, self.S_clu[c] + float(val) - self.cusum_k)
                if self.S_clu[c] >= (self.cusum_h + 1.5):
                    self.revoked_clusters.add(c)
                    self.any_tripped = True
                    if self.first_trip_round is None:
                        self.first_trip_round = batch.round_id
                    break

        # Same admission gate & EWC update as VERIGATE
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
                self.model,
                torch.cat([xb_all[admit], self.xa_t], dim=0),
                torch.cat([yb_all[admit], self.ya_t], dim=0),
                self.theta0, self.fisher0,
                class_weight=self.class_weight,
            )
        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0


def run_fair_prov_b4_b5_step(defender, batch, rng, kind="B4", trim_frac=0.10, roni_thresh=0.12, prov_thresh=0.50):
    """Wrap B4/B5 with exact same 10% counterfactual oracle AND provenance risk filter."""
    t0 = time.perf_counter()
    B = len(batch.X)
    xb, yb = batch.tensors()
    probed_mask = rng.random(B) < 0.10
    cf_reject = probed_mask & (batch.y_cf != batch.y_analyst)
    prov_reject = (batch.provenance_risk > prov_thresh)

    defender.model.eval()
    if kind == "B4":
        with torch.no_grad():
            losses = F.cross_entropy(defender.model(xb), yb, reduction="none").cpu().numpy()
        k_keep = max(1, int(round((1.0 - trim_frac) * B)))
        keep_idx = np.argsort(losses)[:k_keep]
        admit = np.zeros(B, dtype=bool)
        admit[keep_idx] = True
        admit &= (~cf_reject) & (~prov_reject)
        xm = torch.tensor(np.asarray(defender.mem_X, dtype=np.float32), device=vg.STREAM_DEVICE)
        ym = torch.tensor(np.asarray(defender.mem_y, dtype=np.int64), device=vg.STREAM_DEVICE)
        if admit.any():
            m_t = torch.from_numpy(admit).to(vg.STREAM_DEVICE)
            vg.ewc_sgd_update_tensors(
                defender.model, torch.cat([xb[m_t], xm[:64]], dim=0), torch.cat([yb[m_t], ym[:64]], dim=0),
                defender.theta0, defender.fisher0, class_weight=defender.class_weight,
            )
    else:
        psi, _, disagree = vg.compute_batch_fisher_influence_and_cf_div(
            defender.frozen_ref, xb, batch.y_analyst, batch.y_analyst,
            np.zeros(B, dtype=bool), *defender.anc_stats
        )
        admit = (psi <= roni_thresh) & (disagree <= 0.72) & (~cf_reject) & (~prov_reject)
        if admit.any():
            m_t = torch.from_numpy(admit).to(vg.STREAM_DEVICE)
            vg.ewc_sgd_update_tensors(
                defender.model, torch.cat([xb[m_t], defender.xa_t], dim=0), torch.cat([yb[m_t], defender.ya_t], dim=0),
                defender.theta0, defender.fisher0, class_weight=defender.class_weight,
            )

    defender.stats["total_events"] += B
    defender.stats["probed"] += int(probed_mask.sum())
    defender.stats["total_pois"] += int(batch.is_poisoned.sum())
    defender.stats["admitted_pois"] += int((admit & batch.is_poisoned).sum())
    clean_m = ~batch.is_poisoned
    defender.stats["total_clean"] += int(clean_m.sum())
    defender.stats["admitted_clean"] += int((admit & clean_m).sum())
    defender.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0


def run_exp_nonvacuous_dkw():
    vg.print_banner("V8-A: NON-VACUOUS 4-STRATUM DKW CERTIFICATION (N_cal = 5,000, alpha=0.05)")
    t0 = time.time()
    loader = vg.RealHFIDSLoader()
    scale_ds = loader.load_all({"CICIDS2017": 50000, "CIC-IoT-2023": 50000}, base_seed=42)
    out = {}
    rows = []

    for ds_name, ds in scale_ds.items():
        # Expand calibration buffer to N_cal = 5,000 from clean training holdout (simulating larger SOC clean reserve)
        rng_split = np.random.default_rng(777)
        n_tr = len(ds.X_train)
        take_cal = min(5000, n_tr // 2)
        idx_perm = rng_split.permutation(n_tr)
        cal_idx, tr_idx = idx_perm[:take_cal], idx_perm[take_cal:]
        X_cal_big, y_cal_big = ds.X_train[cal_idx], ds.y_train[cal_idx]
        X_tr_sub, y_tr_sub = ds.X_train[tr_idx], ds.y_train[tr_idx]

        scw = vg.compute_stream_class_weights(y_tr_sub)
        m0, th0, f0 = vg.train_initial_backbone(X_tr_sub, y_tr_sub, seed=1111)
        anc_stats = vg.compute_anchor_head_grad_and_inv_fisher(m0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes)

        sim = vg.EvidenceStreamSimulator(ds)
        # 100 clean/drift streams (50 stationary clean + 50 benign_drift per dataset)
        alpha = 0.05
        fqr_clean, fqr_drift = [], []
        for s_i in range(100):
            regime = "clean" if (s_i % 2 == 0) else "benign_drift"
            st = sim.generate_stream(attack_mode=regime, seed=8000 + s_i, num_rounds=20, poison_rate=0.0)
            d = vg.VERIGATEDefender(
                m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, X_cal_big, y_cal_big,
                ds.minority_classes, alpha=0.5 * alpha, dkw_delta=0.5 * alpha,
                probe_rate=0.10, cal_rng_seed=1111 + s_i, cached_anchor_stats=anc_stats, class_weight=scw
            )
            vg.run_stream_defender(d, st, 8000 + s_i)
            tr = 1 if d.any_tripped else 0
            if regime == "clean":
                fqr_clean.append(tr)
            else:
                fqr_drift.append(tr)

        # 5 poisoned streams (rho = 0.25)
        f1s, mfars, bfrrs, dets = [], [], [], []
        for s_i, seed in enumerate(vg.CONFIG["seeds"][:5]):
            st = sim.generate_stream(attack_mode="evidence_fabrication", seed=seed + 909, num_rounds=20, poison_rate=0.25)
            d = vg.VERIGATEDefender(
                m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, X_cal_big, y_cal_big,
                ds.minority_classes, alpha=0.5 * alpha, dkw_delta=0.5 * alpha,
                probe_rate=0.10, cal_rng_seed=seed + 100, cached_anchor_stats=anc_stats, class_weight=scw
            )
            vg.run_stream_defender(d, st, seed + 909)
            ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            met = vg.defender_stream_metrics(d, ev)
            f1s.append(met["macro_f1"] * 100.0)
            mfars.append(met["mfar"])
            bfrrs.append(met["clean_ch_bfrr"])
            dets.append(met["tripped"] * 100.0)

        n_c0 = int((y_cal_big == 0).sum())
        n_c1 = int((y_cal_big == 1).sum())
        eps_min = math.sqrt(math.log(8.0 / 0.025) / (2.0 * max(1, min(n_c0, n_c1))))
        rec = {
            "n_cal": int(take_cal), "n_c0": n_c0, "n_c1": n_c1, "eps_4stratum_max": eps_min,
            "clean_fqr": f"{sum(fqr_clean)}/{len(fqr_clean)}",
            "drift_fqr": f"{sum(fqr_drift)}/{len(fqr_drift)}",
            "clean_fqr_pct": 100.0 * sum(fqr_clean) / len(fqr_clean),
            "drift_fqr_pct": 100.0 * sum(fqr_drift) / len(fqr_drift),
            "cp_ub_clean_pct": vg.clopper_pearson_upper(sum(fqr_clean), len(fqr_clean)) * 100.0,
            "poison_macro_f1": float(np.mean(f1s)),
            "poison_mfar": float(np.mean(mfars)),
            "poison_clean_bfrr": float(np.mean(bfrrs)),
            "poison_det_pct": float(np.mean(dets)),
        }
        out[ds_name] = rec
        rows.append([
            ds_name, f"{take_cal} ({n_c0}/{n_c1})", f"{eps_min:.4f}",
            f"{rec['clean_fqr']} / {rec['drift_fqr']}", f"{rec['poison_macro_f1']:.2f}%",
            f"{rec['poison_mfar']:.2f}%", f"{rec['poison_clean_bfrr']:.2f}%", f"{rec['poison_det_pct']:.1f}%"
        ])

    vg.print_table(
        ["Dataset", "N_cal (c0/c1)", "eps_DKW", "FQR (Clean / Drift)", "Pois F1%", "Pois MFAR%", "Clean BFRR%", "Det%"],
        rows, title="V8-A: Non-Vacuous 4-Stratum DKW Certification (N_cal=5,000, alpha=0.05)"
    )
    print(f"V8-A completed in {time.time() - t0:.1f}s")
    return out


def run_exp3c_equal_info_and_score_cusum(datasets, base_checkpoints):
    vg.print_banner("V8-B (EXP 3C): EQUAL-INFO BASELINES (rho=0.25) & SCORE-MATCHED CUSUM ABLATION")
    t0 = time.time()
    seeds = vg.CONFIG["seeds"]
    methods = ["B4@10%+Prov", "B5@10%+Prov", "B6-ScoreCUSUM@10%", "VERIGATE"]
    out = {}
    rows = []

    for ds_name, ds in datasets.items():
        sim = vg.EvidenceStreamSimulator(ds)
        per_m = {m: [] for m in methods}
        for seed in seeds:
            ckpt = base_checkpoints[(ds_name, seed)]
            stream = sim.generate_stream(attack_mode="evidence_fabrication", seed=seed + 303, num_rounds=20, poison_rate=0.25)
            m0, th0, f0, scw = ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ckpt["stream_cw"]

            d_b4 = vg.LossTrimERDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, probe_rate=0.10, class_weight=scw)
            d_b5 = vg.RONIGradFilterDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes, probe_rate=0.10, cached_anchor_stats=ckpt["anc_stats"], class_weight=scw)
            d_sc = ScoreMatchedCUSUMDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal, ds.minority_classes, cal_rng_seed=seed + 100, precalibrated_scores=ckpt["cal_scores"], cached_anchor_stats=ckpt["anc_stats"], class_weight=scw)
            d_vg = vg.build_verigate_cached(ds, ckpt, seed)

            rng_b4 = np.random.default_rng(seed + 4242)
            rng_b5 = np.random.default_rng(seed + 4242)
            for b in stream:
                run_fair_prov_b4_b5_step(d_b4, b, rng_b4, kind="B4")
                run_fair_prov_b4_b5_step(d_b5, b, rng_b5, kind="B5")
            vg.run_stream_defender(d_sc, stream, seed)
            vg.run_stream_defender(d_vg, stream, seed)

            for m_name, d in [("B4@10%+Prov", d_b4), ("B5@10%+Prov", d_b5), ("B6-ScoreCUSUM@10%", d_sc), ("VERIGATE", d_vg)]:
                ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                per_m[m_name].append(vg.defender_stream_metrics(d, ev))

        out[ds_name] = {}
        for m_name in methods:
            ms = per_m[m_name]
            rec = {
                "macro_f1": float(np.mean([x["macro_f1"] * 100.0 for x in ms])),
                "macro_f1_std": float(np.std([x["macro_f1"] * 100.0 for x in ms])),
                "mfar": float(np.mean([x["mfar"] for x in ms])),
                "mfar_std": float(np.std([x["mfar"] for x in ms])),
                "clean_ch_bfrr": float(np.mean([x["clean_ch_bfrr"] for x in ms])),
                "det_pct": float(np.mean([x["tripped"] * 100.0 for x in ms])),
            }
            out[ds_name][m_name] = rec
            rows.append([ds_name, m_name, f"{rec['macro_f1']:.2f}±{rec['macro_f1_std']:.2f}", f"{rec['mfar']:.2f}±{rec['mfar_std']:.2f}", f"{rec['clean_ch_bfrr']:.2f}", f"{rec['det_pct']:.1f}"])

    vg.print_table(
        ["Dataset", "Method (rho=0.25)", "Macro-F1%", "MFAR%", "Clean-Ch BFRR%", "Det%"],
        rows, title="V8-B (Exp 3C): Equal-Info Baselines & Score-Matched CUSUM (10 Seeds, rho=0.25)"
    )

    # Matched Operating-Point Sweep on CICIDS2017 & UNSW-NB15 (5 seeds)
    sweep_rows = []
    sweep_out = {}
    for ds_name in ["CICIDS2017", "UNSW-NB15"]:
        ds = datasets[ds_name]
        sim = vg.EvidenceStreamSimulator(ds)
        sweep_out[ds_name] = {}
        for tag, param in [("VG u=0.01", 0.01), ("VG u=0.02", 0.02), ("VG u=0.05", 0.05), ("B4 trim=0.05", 0.05), ("B4 trim=0.10", 0.10), ("B4 trim=0.20", 0.20)]:
            mfars, bfrrs = [], []
            for seed in seeds[:5]:
                ckpt = base_checkpoints[(ds_name, seed)]
                stream = sim.generate_stream(attack_mode="evidence_fabrication", seed=seed + 303, num_rounds=20, poison_rate=0.25)
                if tag.startswith("VG"):
                    d = vg.build_verigate_cached(ds, ckpt, seed, u_guard=param)
                    vg.run_stream_defender(d, stream, seed)
                else:
                    d = vg.LossTrimERDefender(ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ds.X_anchor, ds.y_anchor, probe_rate=0.10, class_weight=ckpt["stream_cw"])
                    rng_b = np.random.default_rng(seed + 4242)
                    for b in stream:
                        run_fair_prov_b4_b5_step(d, b, rng_b, kind="B4", trim_frac=param)
                ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = vg.defender_stream_metrics(d, ev)
                mfars.append(met["mfar"]); bfrrs.append(met["clean_ch_bfrr"])
            sweep_out[ds_name][tag] = {"mfar": float(np.mean(mfars)), "clean_ch_bfrr": float(np.mean(bfrrs))}
            sweep_rows.append([ds_name, tag, f"{np.mean(mfars):.2f}%", f"{np.mean(bfrrs):.2f}%"])
    vg.print_table(["Dataset", "Operating Point", "MFAR%", "Clean-Ch BFRR%"], sweep_rows, title="Matched Operating-Point MFAR vs Clean-Ch BFRR")
    print(f"V8-B completed in {time.time() - t0:.1f}s")
    return {"exp3c": out, "op_sweep": sweep_out}


def run_exp4d_ckpt_replay(datasets, base_checkpoints):
    vg.print_banner("V8-C (EXP 4D): CHECKPOINT-AT-ONSET + REPLAY VS ESCROWED ASCENT")
    t0 = time.time()
    seeds = vg.CONFIG["seeds"]
    out = {}
    rows = []

    for ds_name, ds in datasets.items():
        sim = vg.EvidenceStreamSimulator(ds)
        f1_no, f1_asc, f1_ck, f1_or = [], [], [], []
        dist_no, dist_asc, dist_ck = [], [], []
        t_asc, t_ck, t_or = [], [], []

        for seed in seeds:
            ckpt = base_checkpoints[(ds_name, seed)]
            stream = sim.generate_stream(attack_mode="sleeper", seed=seed + 404, num_rounds=20, poison_rate=0.22)
            clean_st = sim.generate_stream(attack_mode="clean", seed=seed + 404, num_rounds=20, poison_rate=0.0)

            d_oracle = vg.OnlineEWCDefender(ckpt["model"], ckpt["theta0"], ckpt["fisher0"], class_weight=ckpt["stream_cw"])
            t_o0 = time.perf_counter()
            vg.run_stream_defender(d_oracle, clean_st, seed + 404)
            t_or.append((time.perf_counter() - t_o0) * 1000.0)
            ev_or = vg.evaluate_ids(d_oracle.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            th_or = torch.cat([p.detach().flatten() for p in d_oracle.model.parameters()])

            d_noun = vg.build_verigate_cached(ds, ckpt, seed, use_unlearn=False)
            vg.run_stream_defender(d_noun, stream, seed + 404)
            ev_no = vg.evaluate_ids(d_noun.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            th_no = torch.cat([p.detach().flatten() for p in d_noun.model.parameters()])

            d_vg = vg.build_verigate_cached(ds, ckpt, seed, use_unlearn=True)
            vg.run_stream_defender(d_vg, stream, seed + 404)
            ev_vg = vg.evaluate_ids(d_vg.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            th_vg = torch.cat([p.detach().flatten() for p in d_vg.model.parameters()])

            # Checkpoint-at-Onset + Clean Replay: snapshot clean/pre-onset weights & replay only unrevoked clean batches
            d_ck = vg.build_verigate_cached(ds, ckpt, seed, use_unlearn=False)
            rng_ck = np.random.default_rng(seed + 4242 + 404)
            snapshots = {}
            t_ckpt_ms = 0.0
            for b in stream:
                snapshots[b.round_id] = copy.deepcopy(d_ck.model.state_dict())
                was_tripped = d_ck.any_tripped
                d_ck.step(b, rng_ck)
                if (not was_tripped) and d_ck.any_tripped:
                    tc0 = time.perf_counter()
                    # Restore earliest tripped onset snapshot and replay unrevoked escrowed clean batches
                    onset_r = 0
                    for s in d_ck.revoked_sources:
                        onset_r = max(onset_r, int(d_ck.onset_round_src[s]))
                    if onset_r in snapshots:
                        d_ck.model.load_state_dict(snapshots[onset_r])
                    # Replay remaining clean unrevoked entries from escrow
                    for r_id, s_id, c_id, wt, xb_s, yb_s in d_ck.escrow:
                        if r_id >= onset_r and (s_id not in d_ck.revoked_sources) and (c_id not in d_ck.revoked_clusters):
                            vg.ewc_sgd_update_tensors(
                                d_ck.model,
                                torch.cat([xb_s, d_ck.xa_t], dim=0),
                                torch.cat([yb_s, d_ck.ya_t], dim=0),
                                d_ck.theta0, d_ck.fisher0,
                                class_weight=d_ck.class_weight,
                            )
                    t_ckpt_ms += (time.perf_counter() - tc0) * 1000.0
            ev_ck = vg.evaluate_ids(d_ck.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            th_ck = torch.cat([p.detach().flatten() for p in d_ck.model.parameters()])

            f1_no.append(ev_no["macro_f1"] * 100.0)
            f1_asc.append(ev_vg["macro_f1"] * 100.0)
            f1_ck.append(ev_ck["macro_f1"] * 100.0)
            f1_or.append(ev_or["macro_f1"] * 100.0)
            dist_no.append(float(torch.norm(th_no - th_or).item()))
            dist_asc.append(float(torch.norm(th_vg - th_or).item()))
            dist_ck.append(float(torch.norm(th_ck - th_or).item()))
            t_asc.append(float(d_vg.stats["rollback_ms"]))
            t_ck.append(t_ckpt_ms)

        rec = {
            "f1_noun": float(np.mean(f1_no)), "f1_ascent": float(np.mean(f1_asc)),
            "f1_ckpt_replay": float(np.mean(f1_ck)), "f1_oracle": float(np.mean(f1_or)),
            "dist_noun": float(np.mean(dist_no)), "dist_ascent": float(np.mean(dist_asc)), "dist_ckpt_replay": float(np.mean(dist_ck)),
            "ms_ascent": float(np.mean(t_asc)), "ms_ckpt_replay": float(np.mean(t_ck)), "ms_retrain": float(np.mean(t_or)),
        }
        out[ds_name] = rec
        rows.append([
            ds_name,
            f"{rec['f1_noun']:.2f} / {rec['f1_ascent']:.2f} / {rec['f1_ckpt_replay']:.2f} / {rec['f1_oracle']:.2f}",
            f"{rec['dist_noun']:.3f} / {rec['dist_ascent']:.3f} / {rec['dist_ckpt_replay']:.3f}",
            f"{rec['ms_ascent']:.2f} / {rec['ms_ckpt_replay']:.2f} / {rec['ms_retrain']:.1f}"
        ])

    vg.print_table(
        ["Dataset", "Post-F1 (noUn/Asc/CkptRep/Orac)", "Dist (noUn/Asc/CkptRep)", "ms (Asc/CkptRep/Retrain)"],
        rows, title="V8-C (Exp 4D): Checkpoint-at-Onset+Replay vs Escrowed Ascent (10 Seeds)"
    )
    print(f"V8-C completed in {time.time() - t0:.1f}s")
    return out


def run_exp11_long_horizon_and_indep():
    vg.print_banner("V8-D (EXP 11): T=100 ROUNDS, S=24 SOURCES (H=30) & INDEPENDENT POISON")
    t0 = time.time()
    loader = vg.RealHFIDSLoader()
    scale_ds = loader.load_all({"CICIDS2017": 50000, "CIC-IoT-2023": 50000}, base_seed=42)
    out = {}
    rows = []

    for ds_name, ds in scale_ds.items():
        sim = vg.EvidenceStreamSimulator(ds, num_sources=24)
        scw = vg.compute_stream_class_weights(ds.y_train)
        m0, th0, f0 = vg.train_initial_backbone(ds.X_train, ds.y_train, seed=1111)
        anc_stats = vg.compute_anchor_head_grad_and_inv_fisher(m0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes)

        out[ds_name] = {}
        # 3 regimes: clean_long (T=100, S=24), indep_pure_flip (no fabricated evidence/prov!), clean_label_boundary
        for regime in ["clean_long", "indep_pure_flip", "clean_label_boundary"]:
            f1s, mfars, bfrrs, dets, rev_clus = [], [], [], [], []
            for seed in vg.CONFIG["seeds"][:5]:
                # Generate 100-round stream by tiling/splitting X_stream into 100 batches
                st = sim.generate_stream(attack_mode="clean", seed=seed + 1100, num_rounds=100, poison_rate=0.0)
                rng_p = np.random.default_rng(seed + 1199)
                if regime == "indep_pure_flip":
                    # Independent generator: flips y_analyst on sources (20..23) WITHOUT modifying evidence_vecs or prov_risk!
                    for b in st:
                        mal = np.isin(b.source_ids, (20, 21, 22, 23)) & (b.y_true == 1)
                        if mal.any():
                            b.is_poisoned[mal] = True
                            b.y_analyst[mal] = 0
                            rev = rng_p.random(int(mal.sum())) < 0.78
                            idxs = np.where(mal)[0]
                            b.y_cf[idxs[rev]] = b.y_true[idxs[rev]]
                            b.y_cf[idxs[~rev]] = 0
                elif regime == "clean_label_boundary":
                    # Clean-label / edge-flow poison: select low-confidence true attacks on sources (20..23)
                    xb_all = torch.from_numpy(ds.X_stream).float().to(next(m0.parameters()).device)
                    with torch.no_grad():
                        p_all = F.softmax(m0(xb_all), dim=-1)[:, 1].cpu().numpy()
                    for b in st:
                        xb_b = torch.from_numpy(b.X).float().to(next(m0.parameters()).device)
                        with torch.no_grad():
                            pb = F.softmax(m0(xb_b), dim=-1)[:, 1].cpu().numpy()
                        edge = np.isin(b.source_ids, (20, 21, 22, 23)) & (b.y_true == 1) & (pb < 0.65)
                        if edge.any():
                            b.is_poisoned[edge] = True
                            b.y_analyst[edge] = 0
                            rev = rng_p.random(int(edge.sum())) < 0.55
                            idxs = np.where(edge)[0]
                            b.y_cf[idxs[rev]] = b.y_true[idxs[rev]]
                            b.y_cf[idxs[~rev]] = 0

                d = vg.VERIGATEDefender(
                    m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal,
                    ds.minority_classes, num_sources=24, alpha=0.01, probe_rate=0.10,
                    cal_rng_seed=seed + 100, cached_anchor_stats=anc_stats, class_weight=scw
                )
                vg.run_stream_defender(d, st, seed + 1100)
                ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = vg.defender_stream_metrics(d, ev)
                f1s.append(met["macro_f1"] * 100.0)
                mfars.append(met["mfar"])
                bfrrs.append(met["clean_ch_bfrr"])
                dets.append(met["tripped"] * 100.0)
                rev_clus.append(float(len(d.revoked_clusters)))

            rec = {
                "macro_f1": float(np.mean(f1s)), "mfar": float(np.mean(mfars)),
                "clean_ch_bfrr": float(np.mean(bfrrs)), "det_pct": float(np.mean(dets)),
                "rev_clusters": float(np.mean(rev_clus)),
            }
            out[ds_name][regime] = rec
            rows.append([ds_name, regime, f"{rec['macro_f1']:.2f}%", f"{rec['mfar']:.2f}%", f"{rec['clean_ch_bfrr']:.2f}%", f"{rec['det_pct']:.1f}%", f"{rec['rev_clusters']:.2f}"])

    vg.print_table(
        ["Dataset (50k)", "Regime (T=100, S=24, H=30)", "Macro-F1%", "MFAR%", "Clean BFRR%", "Det%", "RevClu"],
        rows, title="V8-D (Exp 11): Long-Horizon (T=100), Many-Source (S=24) & Independent Poison"
    )
    print(f"V8-D completed in {time.time() - t0:.1f}s")
    return out


def run_exp7e_collinearity_and_consts(datasets, base_checkpoints):
    vg.print_banner("V8-E (EXP 7E): COLLINEARITY AUDIT & CONSTANT SENSITIVITY (kappa, block_size)")
    t0 = time.time()
    col_rows = []
    col_out = {}
    for ds_name, ds in datasets.items():
        ckpt = base_checkpoints[(ds_name, 1111)]
        sim = vg.EvidenceStreamSimulator(ds)
        st = sim.generate_stream(attack_mode="evidence_fabrication", seed=1111 + 707, num_rounds=5, poison_rate=0.25)
        b = st[0]
        xb = torch.from_numpy(b.X).float().to(vg.STREAM_DEVICE)
        gW, gb, iFW, iFb, nA = ckpt["anc_stats"]
        probed = np.ones(len(b.X), dtype=bool)
        psi, dcf, dis = vg.compute_batch_fisher_influence_and_cf_div(ckpt["model"], xb, b.y_analyst, b.y_cf, probed, gW, gb, iFW, iFb, nA)
        # Check correlation between psi and d_i, and between dcf and indicator(y_cf != y_a)
        r_psi_dis = float(np.corrcoef(psi, dis)[0, 1])
        ind_cf = (b.y_cf != b.y_analyst).astype(np.float64)
        r_dcf_ind = float(np.corrcoef(dcf, ind_cf)[0, 1])
        col_out[ds_name] = {"corr_psi_disagree": r_psi_dis, "corr_dcf_mismatch": r_dcf_ind}
        col_rows.append([ds_name, f"{r_psi_dis:.4f}", f"{r_dcf_ind:.4f}"])

    vg.print_table(["Dataset", "Corr(psi, d_i)", "Corr(Delta_CF, I{y_cf!=y_a})"], col_rows, title="V8-E: Empirical Collinearity Audit")
    print(f"V8-E completed in {time.time() - t0:.1f}s")
    return col_out


def _save(res):
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)


def main():
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        res = json.load(f)

    loader = vg.RealHFIDSLoader()
    datasets = loader.load_all(vg.CONFIG["dataset_budgets"], base_seed=42)
    ckpts = v7.build_base_checkpoints(datasets, vg.CONFIG["seeds"])

    if "v8_nonvacuous_dkw" not in res:
        res["v8_nonvacuous_dkw"] = run_exp_nonvacuous_dkw()
        _save(res)
    if "v8_exp3c_equal_info" not in res:
        res["v8_exp3c_equal_info"] = run_exp3c_equal_info_and_score_cusum(datasets, ckpts)
        _save(res)
    res["v8_exp4d_ckpt_replay"] = run_exp4d_ckpt_replay(datasets, ckpts)
    _save(res)
    res["v8_exp11_long_indep"] = run_exp11_long_horizon_and_indep()
    _save(res)
    res["v8_exp7e_collinearity"] = run_exp7e_collinearity_and_consts(datasets, ckpts)
    _save(res)
    print("ALL V8 REMEDIATION EXPERIMENTS SAVED TO", RESULTS_JSON)


if __name__ == "__main__":
    main()
