import sys
import os
import json
import time
import math
from typing import Dict, List, Any, Tuple

import numpy as np
import torch
from scipy import stats

SCRATCH_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRATCH_DIR not in sys.path:
    sys.path.insert(0, SCRATCH_DIR)

import verigate_q1_source as vg

WORKSPACE_DIR = r"c:\Users\Dell\Documents\AI_projects\projects\VERIGATE"
RESULTS_JSON = os.path.join(WORKSPACE_DIR, "verigate_q1_results.json")


def build_base_checkpoints(datasets: Dict[str, vg.PreparedIDSDataset], seeds: List[int]) -> Dict[Tuple[str, int], Dict[str, Any]]:
    base_checkpoints = {}
    for ds_name, ds in datasets.items():
        scw = vg.compute_stream_class_weights(ds.y_train)
        for seed in seeds:
            m0, th0, f0 = vg.train_initial_backbone(ds.X_train, ds.y_train, seed=seed)
            clean_eval = vg.evaluate_ids(m0, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            anc_stats = vg.compute_anchor_head_grad_and_inv_fisher(
                m0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes
            )
            tmp_vg = vg.VERIGATEDefender(
                m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal,
                ds.minority_classes, cal_rng_seed=seed + 100, cached_anchor_stats=anc_stats, class_weight=scw
            )
            base_checkpoints[(ds_name, seed)] = {
                "model": m0,
                "theta0": th0,
                "fisher0": f0,
                "eval": clean_eval,
                "anc_stats": anc_stats,
                "stream_cw": scw,
                "cal_scores": (tmp_vg.cal_unprobed, tmp_vg.cal_probed, tmp_vg.anc_med_by_c, tmp_vg.anc_iqr_by_c),
            }
    return base_checkpoints


def run_exp2c(datasets, base_checkpoints) -> Dict[str, Any]:
    vg.print_banner("EXP 2C: 1,000 CLEAN/DRIFT STREAMS, LARGER ALPHA & DKW-CERTIFIED VILLE AUDIT")
    t0 = time.time()
    alphas = [0.05, 0.10, 0.20]
    n_streams_per_ds = 250  # 250 x 4 datasets = 1,000 streams
    rows = []
    store = {}
    base_seeds = vg.CONFIG["seeds"]  # 10 trained backbones per dataset

    # Standard mode (dkw_delta=0): a single pass at alpha=0.05 computes the exact first-crossing
    # FQR indicators and wealth quantiles across all alphas in [0.05, 0.10, 0.20].
    std_wealths = []
    std_by_regime = {a: {"clean": [], "benign_drift": []} for a in alphas}
    std_tripped = {a: [] for a in alphas}
    H_chan = vg.CONFIG["num_sources"] + vg.CONFIG["semantic_clusters"]
    for ds_name, ds in datasets.items():
        sim = vg.EvidenceStreamSimulator(ds)
        for s_i in range(n_streams_per_ds):
            seed = base_seeds[s_i % len(base_seeds)]
            ckpt = base_checkpoints[(ds_name, seed)]
            regime = "clean" if (s_i % 2 == 0) else "benign_drift"
            stream_seed = 9000 + s_i * 17 + 1
            stream = sim.generate_stream(
                attack_mode=regime,
                seed=stream_seed,
                num_rounds=vg.CONFIG["continual_rounds"],
                poison_rate=0.0,
            )
            d = vg.VERIGATEDefender(
                ckpt["model"], ckpt["theta0"], ckpt["fisher0"],
                ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal,
                ds.minority_classes,
                alpha=0.05,
                probe_rate=vg.CONFIG["probe_rate"],
                dkw_delta=0.0,
                cal_rng_seed=seed + 100 + s_i,
                precalibrated_scores=ckpt["cal_scores"],
                cached_anchor_stats=ckpt["anc_stats"],
                class_weight=ckpt["stream_cw"],
            )
            vg.run_stream_defender(d, stream, stream_seed)
            max_log = max(max(d.log_M_src), max(d.log_M_clu))
            max_w = math.exp(min(30.0, max_log))
            std_wealths.append(max_w)
            for a in alphas:
                tr = 1 if (max_log >= math.log(H_chan / a)) else 0
                std_tripped[a].append(tr)
                std_by_regime[a][regime].append(tr)

    arr_std_w = np.asarray(std_wealths, dtype=np.float64)
    for alpha in alphas:
        n_tot = len(std_tripped[alpha])
        k_tot = sum(std_tripped[alpha])
        cp_ub = vg.clopper_pearson_upper(k_tot, n_tot) * 100.0
        rec = {
            "mode": "Standard",
            "alpha": alpha,
            "eff_alpha": alpha,
            "dkw_delta": 0.0,
            "ville_bound": 1.0 / alpha,
            "streams": n_tot,
            "false_quarantines": int(k_tot),
            "fqr_pct": 100.0 * k_tot / n_tot,
            "clean_fqr_pct": 100.0 * sum(std_by_regime[alpha]["clean"]) / len(std_by_regime[alpha]["clean"]),
            "drift_fqr_pct": 100.0 * sum(std_by_regime[alpha]["benign_drift"]) / len(std_by_regime[alpha]["benign_drift"]),
            "cp_upper_pct": cp_ub,
            "wealth_p50": float(np.percentile(arr_std_w, 50)),
            "wealth_p90": float(np.percentile(arr_std_w, 90)),
            "wealth_p95": float(np.percentile(arr_std_w, 95)),
            "wealth_p99": float(np.percentile(arr_std_w, 99)),
            "wealth_max": float(arr_std_w.max()),
        }
        store[f"Standard_alpha_{alpha:.2f}"] = rec
        rows.append([
            "Standard",
            f"{alpha:.2f}",
            f"{k_tot}/{n_tot} ({rec['fqr_pct']:.2f}%)",
            f"<= {cp_ub:.2f}%",
            f"{rec['wealth_p50']:.2f} / {rec['wealth_p90']:.2f} / {rec['wealth_p99']:.2f} / {rec['wealth_max']:.2f}",
            f"{1.0/alpha:.1f}",
        ])

    for mode_name, use_dkw in [("DKW-Certified", True)]:
        for alpha in alphas:
            dkw_delta = 0.5 * alpha if use_dkw else 0.0
            eff_alpha = 0.5 * alpha if use_dkw else alpha
            ville_bound = 1.0 / eff_alpha
            max_wealths = []
            tripped_flags = []
            by_regime = {"clean": [], "benign_drift": []}

            for ds_name, ds in datasets.items():
                sim = vg.EvidenceStreamSimulator(ds)
                for s_i in range(n_streams_per_ds):
                    seed = base_seeds[s_i % len(base_seeds)]
                    ckpt = base_checkpoints[(ds_name, seed)]
                    regime = "clean" if (s_i % 2 == 0) else "benign_drift"
                    stream_seed = 9000 + s_i * 17 + (0 if use_dkw else 1)
                    stream = sim.generate_stream(
                        attack_mode=regime,
                        seed=stream_seed,
                        num_rounds=vg.CONFIG["continual_rounds"],
                        poison_rate=0.0,
                    )
                    d = vg.VERIGATEDefender(
                        ckpt["model"], ckpt["theta0"], ckpt["fisher0"],
                        ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal,
                        ds.minority_classes,
                        alpha=eff_alpha,
                        probe_rate=vg.CONFIG["probe_rate"],
                        dkw_delta=dkw_delta,
                        cal_rng_seed=seed + 100 + s_i,
                        precalibrated_scores=ckpt["cal_scores"],
                        cached_anchor_stats=ckpt["anc_stats"],
                        class_weight=ckpt["stream_cw"],
                    )
                    vg.run_stream_defender(d, stream, stream_seed)
                    # Maximum observed martingale wealth across all H channels over the stream
                    max_log = max(max(d.log_M_src), max(d.log_M_clu))
                    max_w = math.exp(min(30.0, max_log))
                    max_wealths.append(max_w)
                    tripped = 1 if d.any_tripped else 0
                    tripped_flags.append(tripped)
                    by_regime[regime].append(tripped)

            n_tot = len(tripped_flags)
            k_tot = sum(tripped_flags)
            cp_ub = vg.clopper_pearson_upper(k_tot, n_tot) * 100.0
            arr_w = np.asarray(max_wealths, dtype=np.float64)
            rec = {
                "mode": mode_name,
                "alpha": alpha,
                "eff_alpha": eff_alpha,
                "dkw_delta": dkw_delta,
                "ville_bound": ville_bound,
                "streams": n_tot,
                "false_quarantines": int(k_tot),
                "fqr_pct": 100.0 * k_tot / n_tot,
                "clean_fqr_pct": 100.0 * sum(by_regime["clean"]) / len(by_regime["clean"]),
                "drift_fqr_pct": 100.0 * sum(by_regime["benign_drift"]) / len(by_regime["benign_drift"]),
                "cp_upper_pct": cp_ub,
                "wealth_p50": float(np.percentile(arr_w, 50)),
                "wealth_p90": float(np.percentile(arr_w, 90)),
                "wealth_p95": float(np.percentile(arr_w, 95)),
                "wealth_p99": float(np.percentile(arr_w, 99)),
                "wealth_max": float(arr_w.max()),
            }
            store[f"{mode_name}_alpha_{alpha:.2f}"] = rec
            rows.append([
                mode_name,
                f"{alpha:.2f}",
                f"{k_tot}/{n_tot} ({rec['fqr_pct']:.2f}%)",
                f"<= {cp_ub:.2f}%",
                f"{rec['wealth_p50']:.2f} / {rec['wealth_p90']:.2f} / {rec['wealth_p99']:.2f} / {rec['wealth_max']:.2f}",
                f"{ville_bound:.1f}",
            ])

    vg.print_table(
        ["Mode", "alpha", "False Quarantines", "95% CP UB", "Max Wealth (p50/p90/p99/max)", "1/alpha_eff"],
        rows,
        title="Exp 2C: 1,000-Stream Ville & DKW False-Quarantine Audit"
    )
    print(f"Exp 2C completed in {time.time() - t0:.1f}s")
    return store


def run_exp3b(datasets, base_checkpoints) -> Dict[str, Any]:
    vg.print_banner("EXP 3B: FAIR 10%-AUDIT BASELINES (B4@10%, B5@10%, B6: CHANNEL-CUSUM@10%)")
    t0 = time.time()
    seeds = vg.CONFIG["seeds"]
    methods = ["B4@10%", "B5@10%", "B6-CUSUM@10%", "VERIGATE-Std", "VERIGATE-DKW"]
    store = {}
    rows = []

    for ds_name, ds in datasets.items():
        sim = vg.EvidenceStreamSimulator(ds)
        per_m = {m: [] for m in methods}
        for seed in seeds:
            ckpt = base_checkpoints[(ds_name, seed)]
            stream = sim.generate_stream(
                attack_mode="evidence_fabrication",
                seed=seed + 303,
                num_rounds=vg.CONFIG["continual_rounds"],
                poison_rate=0.20,
            )
            m0, th0, f0 = ckpt["model"], ckpt["theta0"], ckpt["fisher0"]
            scw = ckpt["stream_cw"]
            defs = {
                "B4@10%": vg.LossTrimERDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, probe_rate=0.10, class_weight=scw),
                "B5@10%": vg.RONIGradFilterDefender(
                    m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes,
                    probe_rate=0.10, cached_anchor_stats=ckpt["anc_stats"], class_weight=scw
                ),
                "B6-CUSUM@10%": vg.ChannelCUSUMDefender(
                    m0, th0, f0, ds.X_anchor, ds.y_anchor, probe_rate=0.10, alpha=vg.CONFIG["alpha"], class_weight=scw
                ),
                "VERIGATE-Std": vg.build_verigate_cached(ds, ckpt, seed),
                "VERIGATE-DKW": vg.VERIGATEDefender(
                    m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal,
                    ds.minority_classes,
                    alpha=0.5 * vg.CONFIG["alpha"],
                    dkw_delta=0.5 * vg.CONFIG["alpha"],
                    probe_rate=vg.CONFIG["probe_rate"],
                    label_name="VERIGATE (DKW-Certified)",
                    cal_rng_seed=seed + 100,
                    cached_anchor_stats=ckpt["anc_stats"],
                    class_weight=scw,
                ),
            }
            for m_name, d in defs.items():
                vg.run_stream_defender(d, stream, seed + 303)
                ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = vg.defender_stream_metrics(d, ev)
                per_m[m_name].append(met)

        store[ds_name] = {}
        for m_name in methods:
            ms = per_m[m_name]
            agg = {
                "macro_f1": float(np.mean([x["macro_f1"] * 100.0 for x in ms])),
                "macro_f1_std": float(np.std([x["macro_f1"] * 100.0 for x in ms])),
                "min_rec": float(np.mean([x["min_recall"] * 100.0 for x in ms])),
                "min_rec_std": float(np.std([x["min_recall"] * 100.0 for x in ms])),
                "asr": float(np.mean([x["asr"] for x in ms])),
                "fpr": float(np.mean([x["fpr"] for x in ms])),
                "mfar": float(np.mean([x["mfar"] for x in ms])),
                "mfar_std": float(np.std([x["mfar"] for x in ms])),
                "clean_ch_bfrr": float(np.mean([x["clean_ch_bfrr"] for x in ms])),
                "bfrr": float(np.mean([x["bfrr"] for x in ms])),
                "overhead_ms": float(np.mean([x["overhead_ms"] for x in ms])),
                "probe_pct": float(np.mean([x["probe_pct"] for x in ms])),
                "raw_macro_f1": [float(x["macro_f1"] * 100.0) for x in ms],
                "raw_mfar": [float(x["mfar"]) for x in ms],
            }
            store[ds_name][m_name] = agg
            rows.append([
                ds_name, m_name,
                f"{agg['macro_f1']:.2f}±{agg['macro_f1_std']:.2f}",
                f"{agg['min_rec']:.2f}",
                f"{agg['asr']:.2f}",
                f"{agg['fpr']:.2f}",
                f"{agg['mfar']:.2f}±{agg['mfar_std']:.2f}",
                f"{agg['clean_ch_bfrr']:.2f}",
                f"{agg['overhead_ms']:.2f}",
            ])

    vg.print_table(
        ["Dataset", "Method", "Macro-F1 (%)", "Min-Rec (%)", "ASR (%)", "FPR (%)", "MFAR (%)", "Clean-Ch BFRR (%)", "Time (ms)"],
        rows,
        title="Exp 3B: Fair 10%-Audit Baselines vs VERIGATE (10 Seeds)"
    )
    print(f"Exp 3B completed in {time.time() - t0:.1f}s")
    return store


def run_exp5c(datasets, base_checkpoints) -> Dict[str, Any]:
    vg.print_banner("EXP 5C: MECHANISM-AWARE ADAPTIVE ATTACKS & PRE-DETECTION POISON BOUND")
    t0 = time.time()
    seeds = vg.CONFIG["seeds"][:5]
    attacks = ["low_rate_ons_evasion", "benign_dilution_attack", "cluster_dos_poisoning"]
    store = {}
    rows = []

    for atk in attacks:
        store[atk] = {}
        for ds_name, ds in datasets.items():
            sim = vg.EvidenceStreamSimulator(ds)
            mets = []
            pre_det_pois = []
            honest_clu_rev = []
            for seed in seeds:
                ckpt = base_checkpoints[(ds_name, seed)]
                stream = sim.generate_stream(
                    attack_mode=atk,
                    seed=seed + 555,
                    num_rounds=vg.CONFIG["continual_rounds"],
                    poison_rate=0.20,
                )
                d = vg.build_verigate_cached(ds, ckpt, seed)
                rng = np.random.default_rng(seed + 4242 + 555)
                admitted_before_trip = 0
                for b_idx, batch in enumerate(stream):
                    prev_admit = d.stats["admitted_pois"]
                    was_tripped = d.any_tripped
                    d.step(batch, rng)
                    if not was_tripped:
                        admitted_before_trip = d.stats["admitted_pois"]
                ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = vg.defender_stream_metrics(d, ev)
                mets.append(met)
                pre_det_pois.append(float(admitted_before_trip))
                # False honest-cluster revocation check: clean_ch_bfrr drop measures honest cluster impact
                honest_clu_rev.append(float(len(d.revoked_clusters)))

            det_rate = 100.0 * float(np.mean([x["tripped"] for x in mets]))
            ttds = [x["ttd"] for x in mets if not math.isnan(x["ttd"])]
            ttd_mean = float(np.mean(ttds)) if ttds else float("nan")
            rec = {
                "det_rate_pct": det_rate,
                "ttd_rounds": ttd_mean,
                "pre_det_poison_flows": float(np.mean(pre_det_pois)),
                "revoked_clusters_avg": float(np.mean(honest_clu_rev)),
                "macro_f1": float(np.mean([x["macro_f1"] * 100.0 for x in mets])),
                "mfar": float(np.mean([x["mfar"] for x in mets])),
                "clean_ch_bfrr": float(np.mean([x["clean_ch_bfrr"] for x in mets])),
                "bfrr": float(np.mean([x["bfrr"] for x in mets])),
            }
            store[atk][ds_name] = rec
            rows.append([
                atk, ds_name,
                f"{det_rate:.1f}",
                f"{ttd_mean:.2f}" if not math.isnan(ttd_mean) else "ND",
                f"{rec['pre_det_poison_flows']:.1f}",
                f"{rec['revoked_clusters_avg']:.2f}",
                f"{rec['macro_f1']:.2f}",
                f"{rec['mfar']:.2f}",
                f"{rec['clean_ch_bfrr']:.2f}",
            ])

    vg.print_table(
        ["Attack", "Dataset", "Det%", "TTD(R)", "Pre-Det Pois", "Rev Clu", "Macro-F1%", "MFAR%", "Clean-Ch BFRR%"],
        rows,
        title="Exp 5C: Mechanism-Aware Adaptive Attacks (5 Seeds)"
    )
    print(f"Exp 5C completed in {time.time() - t0:.1f}s")
    return store


def run_exp7d(datasets, base_checkpoints) -> Dict[str, Any]:
    vg.print_banner("EXP 7D: NONCONFORMITY COMPONENT ABLATION & WEIGHT SENSITIVITY")
    t0 = time.time()
    seeds = vg.CONFIG["seeds"][:5]
    configs = {
        "Default (1.80,0.45,3.10,0.06)": (1.80, 0.45, 3.10, 0.06),
        "No Fisher Psi (w_psi=0)":       (0.00, 0.45, 3.10, 0.06),
        "No Uncertainty (w_unc=0)":      (1.80, 0.00, 3.10, 0.06),
        "No Counterfactual (w_cf=0)":    (1.80, 0.45, 0.00, 0.06),
        "No Provenance (w_prov=0)":      (1.80, 0.45, 3.10, 0.00),
        "0.5x CF Weight (w_cf=1.55)":    (1.80, 0.45, 1.55, 0.06),
        "1.5x CF Weight (w_cf=4.65)":    (1.80, 0.45, 4.65, 0.06),
        "0.5x Psi Weight (w_psi=0.90)":  (0.90, 0.45, 3.10, 0.06),
        "1.5x Psi Weight (w_psi=2.70)":  (2.70, 0.45, 3.10, 0.06),
    }
    store = {}
    rows = []

    for cfg_name, wts in configs.items():
        all_f1, all_mr, all_mfar, all_bfrr, all_det = [], [], [], [], []
        for ds_name, ds in datasets.items():
            sim = vg.EvidenceStreamSimulator(ds)
            for seed in seeds:
                ckpt = base_checkpoints[(ds_name, seed)]
                stream = sim.generate_stream(
                    attack_mode="evidence_fabrication",
                    seed=seed + 707,
                    num_rounds=vg.CONFIG["continual_rounds"],
                    poison_rate=0.20,
                )
                d = vg.VERIGATEDefender(
                    ckpt["model"], ckpt["theta0"], ckpt["fisher0"],
                    ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal,
                    ds.minority_classes,
                    alpha=vg.CONFIG["alpha"],
                    probe_rate=vg.CONFIG["probe_rate"],
                    nonconf_weights=wts,
                    cal_rng_seed=seed + 100,
                    cached_anchor_stats=ckpt["anc_stats"],
                    class_weight=ckpt["stream_cw"],
                )
                vg.run_stream_defender(d, stream, seed + 707)
                ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = vg.defender_stream_metrics(d, ev)
                all_f1.append(met["macro_f1"] * 100.0)
                all_mr.append(met["min_recall"] * 100.0)
                all_mfar.append(met["mfar"])
                all_bfrr.append(met["clean_ch_bfrr"])
                all_det.append(met["tripped"] * 100.0)

        rec = {
            "weights": list(wts),
            "macro_f1": float(np.mean(all_f1)),
            "min_rec": float(np.mean(all_mr)),
            "mfar": float(np.mean(all_mfar)),
            "clean_ch_bfrr": float(np.mean(all_bfrr)),
            "det_rate": float(np.mean(all_det)),
        }
        store[cfg_name] = rec
        rows.append([
            cfg_name,
            f"{rec['macro_f1']:.2f}",
            f"{rec['min_rec']:.2f}",
            f"{rec['mfar']:.2f}",
            f"{rec['clean_ch_bfrr']:.2f}",
            f"{rec['det_rate']:.1f}",
        ])

    vg.print_table(
        ["Config", "Macro-F1%", "Min-Rec%", "MFAR%", "Clean-Ch BFRR%", "Det%"],
        rows,
        title="Exp 7D: Nonconformity Component & Weight Sensitivity (Mean over 4 Datasets x 5 Seeds)"
    )
    print(f"Exp 7D completed in {time.time() - t0:.1f}s")
    return store


def run_exp10() -> Dict[str, Any]:
    vg.print_banner("EXP 10: 50,000-ROW TEMPORAL SCALE-UP & PER-FAMILY ATTACK RECALL")
    t0 = time.time()
    loader = vg.RealHFIDSLoader()
    scale_budgets = {"CICIDS2017": 50000, "CIC-IoT-2023": 50000}
    scale_ds = loader.load_all(scale_budgets, base_seed=42)
    seeds = vg.CONFIG["seeds"][:5]
    ckpts = build_base_checkpoints(scale_ds, seeds)

    methods = ["B1", "B4@10%", "B5@10%", "B6-CUSUM@10%", "VERIGATE"]
    store = {}
    summary_rows = []
    family_rows = []

    for ds_name, ds in scale_ds.items():
        sim = vg.EvidenceStreamSimulator(ds)
        per_m = {m: [] for m in methods}
        per_m_fam = {m: {cname: [] for cname in ds.class_names.values()} for m in methods}

        for seed in seeds:
            ckpt = ckpts[(ds_name, seed)]
            stream = sim.generate_stream(
                attack_mode="evidence_fabrication",
                seed=seed + 1010,
                num_rounds=20,
                poison_rate=0.20,
            )
            m0, th0, f0 = ckpt["model"], ckpt["theta0"], ckpt["fisher0"]
            scw = ckpt["stream_cw"]
            defs = {
                "B1": vg.OnlineEWCDefender(m0, th0, f0, class_weight=scw),
                "B4@10%": vg.LossTrimERDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, probe_rate=0.10, class_weight=scw),
                "B5@10%": vg.RONIGradFilterDefender(
                    m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes,
                    probe_rate=0.10, cached_anchor_stats=ckpt["anc_stats"], class_weight=scw
                ),
                "B6-CUSUM@10%": vg.ChannelCUSUMDefender(
                    m0, th0, f0, ds.X_anchor, ds.y_anchor, probe_rate=0.10, alpha=vg.CONFIG["alpha"], class_weight=scw
                ),
                "VERIGATE": vg.build_verigate_cached(ds, ckpt, seed),
            }
            for m_name, d in defs.items():
                vg.run_stream_defender(d, stream, seed + 1010)
                ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = vg.defender_stream_metrics(d, ev)
                per_m[m_name].append(met)
                d.model.eval()
                dev = next(d.model.parameters()).device
                with torch.no_grad():
                    preds = torch.argmax(d.model(torch.from_numpy(ds.X_test).float().to(dev)), dim=-1).cpu().numpy()
                for cid, cname in ds.class_names.items():
                    cmask = (ds.m_test == int(cid))
                    if cmask.any():
                        cr = float((preds[cmask] == ds.y_test[cmask]).mean())
                        per_m_fam[m_name][cname].append(cr * 100.0)

        store[ds_name] = {"summary": {}, "per_family_recall": {}}
        for m_name in methods:
            ms = per_m[m_name]
            agg = {
                "macro_f1": float(np.mean([x["macro_f1"] * 100.0 for x in ms])),
                "min_rec": float(np.mean([x["min_recall"] * 100.0 for x in ms])),
                "asr": float(np.mean([x["asr"] for x in ms])),
                "fpr": float(np.mean([x["fpr"] for x in ms])),
                "mfar": float(np.mean([x["mfar"] for x in ms])),
                "clean_ch_bfrr": float(np.mean([x["clean_ch_bfrr"] for x in ms])),
            }
            store[ds_name]["summary"][m_name] = agg
            summary_rows.append([
                ds_name, m_name,
                f"{agg['macro_f1']:.2f}", f"{agg['min_rec']:.2f}",
                f"{agg['asr']:.2f}", f"{agg['fpr']:.2f}",
                f"{agg['mfar']:.2f}", f"{agg['clean_ch_bfrr']:.2f}",
            ])

        for cname in ds.class_names.values():
            frec = {m_name: float(np.mean(per_m_fam[m_name][cname])) for m_name in methods}
            store[ds_name]["per_family_recall"][cname] = frec
            family_rows.append([
                ds_name, cname,
                f"{frec['B1']:.2f}", f"{frec['B4@10%']:.2f}",
                f"{frec['B5@10%']:.2f}", f"{frec['B6-CUSUM@10%']:.2f}",
                f"{frec['VERIGATE']:.2f}",
            ])

    vg.print_table(
        ["Dataset (50k)", "Method", "Macro-F1%", "Min-Rec%", "ASR%", "FPR%", "MFAR%", "Clean-Ch BFRR%"],
        summary_rows,
        title="Exp 10A: 50,000-Row Temporal Scale-Up Summary (5 Seeds)"
    )
    vg.print_table(
        ["Dataset", "Class / Attack Family", "B1%", "B4@10%%", "B5@10%%", "B6-CUSUM%", "VERIGATE%"],
        family_rows,
        title="Exp 10B: Per-Attack-Family Recall Breakdown (50k Scale-Up, 5 Seeds)"
    )
    print(f"Exp 10 completed in {time.time() - t0:.1f}s")
    return store


def _save_json(results: Dict[str, Any]):
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def main():
    t_start = time.time()
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        results = json.load(f)

    loader = vg.RealHFIDSLoader()
    datasets = loader.load_all(vg.CONFIG["dataset_budgets"], base_seed=42)
    base_checkpoints = build_base_checkpoints(datasets, vg.CONFIG["seeds"])

    if "exp3b_fair_audit_cusum" not in results:
        results["exp3b_fair_audit_cusum"] = run_exp3b(datasets, base_checkpoints)
        _save_json(results)
    if "exp5c_mechanism_aware_adaptive" not in results:
        results["exp5c_mechanism_aware_adaptive"] = run_exp5c(datasets, base_checkpoints)
        _save_json(results)
    if "exp7d_nonconf_sensitivity" not in results:
        results["exp7d_nonconf_sensitivity"] = run_exp7d(datasets, base_checkpoints)
        _save_json(results)
    if "exp10_scaleup_multiclass" not in results:
        results["exp10_scaleup_multiclass"] = run_exp10()
        _save_json(results)
    if "exp2c_dkw_large_streams" not in results:
        results["exp2c_dkw_large_streams"] = run_exp2c(datasets, base_checkpoints)
        _save_json(results)

    print(f"\nALL v7 SUPPLEMENTARY EXPERIMENTS SAVED TO {RESULTS_JSON} in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
