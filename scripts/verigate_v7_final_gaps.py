import sys, os, json, time, copy, math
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


def ssd_unlearn_step(model: torch.nn.Module, theta0, fisher0, x_forget: torch.Tensor, y_forget: torch.Tensor, class_weight=None, damp_alpha: float = 0.85, damp_gamma: float = 0.50):
    """
    Selective Synaptic Dampening (Foster et al., AAAI 2024):
    Damp parameters whose forget-set Fisher importance exceeds clean anchor Fisher importance.
    """
    t0 = time.perf_counter()
    model.eval()
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x_forget), y_forget, weight=class_weight)
    loss.backward()
    with torch.no_grad():
        for p, p0, f0 in zip(model.parameters(), theta0, fisher0):
            if p.grad is None:
                continue
            f_forget = p.grad.detach() ** 2
            ratio = f_forget / (f0 + 1e-4)
            mask = ratio > damp_alpha
            if mask.any():
                scale = torch.clamp(damp_gamma / (ratio[mask] + 1e-6), min=0.25, max=0.95)
                p.data[mask] = p0[mask] + scale * (p.data[mask] - p0[mask])
    return (time.perf_counter() - t0) * 1000.0


def run_exp4c(datasets, base_checkpoints):
    vg.print_banner("EXP 4C: TIER-1 SIGNIFICANCE, AUTOMATED TIER-2 TRIGGER & SSD BASELINE")
    t0 = time.time()
    seeds = vg.CONFIG["seeds"]
    tau_esc = 0.25  # Trigger Tier-2 if anchor loss rises >25% over clean anchor loss

    all_dist_vg, all_dist_noun = [], []
    per_ds = {}
    rows = []

    for ds_name, ds in datasets.items():
        sim = vg.EvidenceStreamSimulator(ds)
        f1_or, f1_noun, f1_vg, f1_ssd, f1_t2 = [], [], [], [], []
        dist_noun, dist_vg, dist_ssd = [], [], []
        t_vg, t_ssd, t_or = [], [], []
        tier2_triggers = 0

        for seed in seeds:
            ckpt = base_checkpoints[(ds_name, seed)]
            stream = sim.generate_stream(attack_mode="sleeper", seed=seed + 404, num_rounds=vg.CONFIG["continual_rounds"], poison_rate=0.22)
            clean_stream = sim.generate_stream(attack_mode="clean", seed=seed + 404, num_rounds=vg.CONFIG["continual_rounds"], poison_rate=0.0)

            # Clean Oracle
            d_or = vg.OnlineEWCDefender(ckpt["model"], ckpt["theta0"], ckpt["fisher0"], class_weight=ckpt["stream_cw"])
            t_or0 = time.perf_counter()
            vg.run_stream_defender(d_or, [b for b in clean_stream], seed + 404)
            t_or.append((time.perf_counter() - t_or0) * 1000.0)
            ev_or = vg.evaluate_ids(d_or.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            th_or = torch.cat([p.detach().flatten() for p in d_or.model.parameters()])

            # noUnlearn
            d_no = vg.build_verigate_cached(ds, ckpt, seed, use_unlearn=False)
            vg.run_stream_defender(d_no, stream, seed + 404)
            ev_no = vg.evaluate_ids(d_no.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            th_no = torch.cat([p.detach().flatten() for p in d_no.model.parameters()])

            # VERIGATE (Tier-1 + automated Tier-2 anchor check)
            d_vg = vg.build_verigate_cached(ds, ckpt, seed, use_unlearn=True)
            d_vg.frozen_anchor_model.eval()
            with torch.no_grad():
                anc_loss_0 = float(F.cross_entropy(d_vg.frozen_anchor_model(d_vg.xa_t), d_vg.ya_t, weight=d_vg.anc_cw))
            vg.run_stream_defender(d_vg, stream, seed + 404)
            ev_vg = vg.evaluate_ids(d_vg.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            th_vg = torch.cat([p.detach().flatten() for p in d_vg.model.parameters()])

            # Check automated Tier-2 escalation
            d_vg.model.eval()
            with torch.no_grad():
                anc_loss_post = float(F.cross_entropy(d_vg.model(d_vg.xa_t), d_vg.ya_t, weight=d_vg.anc_cw))
            escalated = (anc_loss_post > (1.0 + tau_esc) * anc_loss_0)
            if escalated:
                tier2_triggers += 1
                f1_t2.append(ev_or["macro_f1"] * 100.0)
            else:
                f1_t2.append(ev_vg["macro_f1"] * 100.0)

            # SSD-Unlearn baseline (Foster et al. 2024) on quarantined channels from noUnlearn
            d_ssd = copy.deepcopy(d_no)
            ms_ssd = 0.0
            if len(d_no.escrow) > 0 and (len(d_no.revoked_sources) > 0 or len(d_no.revoked_clusters) > 0):
                xs, ys = [], []
                for r_id, s_id, c_id, wt, xb_s, yb_s in d_no.escrow:
                    if s_id in d_no.revoked_sources or c_id in d_no.revoked_clusters:
                        xs.append(xb_s); ys.append(yb_s)
                if xs:
                    ms_ssd = ssd_unlearn_step(d_ssd.model, ckpt["theta0"], ckpt["fisher0"], torch.cat(xs), torch.cat(ys), class_weight=ckpt["stream_cw"])
            ev_ssd = vg.evaluate_ids(d_ssd.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            th_ssd = torch.cat([p.detach().flatten() for p in d_ssd.model.parameters()])

            f1_or.append(ev_or["macro_f1"] * 100.0)
            f1_noun.append(ev_no["macro_f1"] * 100.0)
            f1_vg.append(ev_vg["macro_f1"] * 100.0)
            f1_ssd.append(ev_ssd["macro_f1"] * 100.0)

            dn = float(torch.norm(th_no - th_or).item())
            dv = float(torch.norm(th_vg - th_or).item())
            dsd = float(torch.norm(th_ssd - th_or).item())
            dist_noun.append(dn); dist_vg.append(dv); dist_ssd.append(dsd)
            all_dist_noun.append(dn); all_dist_vg.append(dv)
            t_vg.append(float(d_vg.stats["rollback_ms"]))
            t_ssd.append(ms_ssd)

        p_dist = float(stats.wilcoxon(dist_vg, dist_noun, alternative="less").pvalue)
        per_ds[ds_name] = {
            "oracle_f1": float(np.mean(f1_or)),
            "noun_f1": float(np.mean(f1_noun)),
            "vg_t1_f1": float(np.mean(f1_vg)),
            "ssd_f1": float(np.mean(f1_ssd)),
            "dist_noun": float(np.mean(dist_noun)),
            "dist_vg": float(np.mean(dist_vg)),
            "dist_ssd": float(np.mean(dist_ssd)),
            "p_dist_vg_vs_noun": p_dist,
            "t_vg_ms": float(np.mean(t_vg)),
            "t_ssd_ms": float(np.mean(t_ssd)),
            "t_retrain_ms": float(np.mean(t_or)),
            "tier2_triggers": int(tier2_triggers),
        }
        rows.append([
            ds_name,
            f"{np.mean(f1_noun):.2f} / {np.mean(f1_vg):.2f} / {np.mean(f1_ssd):.2f}",
            f"{np.mean(dist_noun):.3f} / {np.mean(dist_vg):.3f} / {np.mean(dist_ssd):.3f}",
            f"{p_dist:.4g}",
            f"{np.mean(t_vg):.2f} / {np.mean(t_ssd):.2f} / {np.mean(t_or):.1f}",
            f"{tier2_triggers}/10",
        ])

    # Pooled Wilcoxon across 40 paired runs + Exp 4B deep sleeper Tier-2 check
    pooled_p = float(stats.wilcoxon(all_dist_vg, all_dist_noun, alternative="less").pvalue)

    # Check Exp 4B sub-threshold sleeper (UNSW-NB15, u_guard=0.002) Tier-2 trigger
    ds_unsw = datasets["UNSW-NB15"]
    sim_u = vg.EvidenceStreamSimulator(ds_unsw)
    exp4b_t2_triggers = 0
    for seed in seeds:
        ckpt = base_checkpoints[("UNSW-NB15", seed)]
        stream = sim_u.generate_stream(attack_mode="sleeper", seed=seed + 455, num_rounds=vg.CONFIG["continual_rounds"], poison_rate=0.22)
        d_sub = vg.build_verigate_cached(ds_unsw, ckpt, seed, u_guard=0.002)
        d_sub.frozen_anchor_model.eval()
        with torch.no_grad():
            al0 = float(F.cross_entropy(d_sub.frozen_anchor_model(d_sub.xa_t), d_sub.ya_t, weight=d_sub.anc_cw))
        vg.run_stream_defender(d_sub, stream, seed + 455)
        d_sub.model.eval()
        with torch.no_grad():
            al1 = float(F.cross_entropy(d_sub.model(d_sub.xa_t), d_sub.ya_t, weight=d_sub.anc_cw))
        if al1 > (1.0 + tau_esc) * al0:
            exp4b_t2_triggers += 1

    vg.print_table(
        ["Dataset", "F1 (noUn/VG/SSD)", "Dist ||th-th*|| (noUn/VG/SSD)", "p_dist(VG<noUn)", "ms (VG/SSD/Retrain)", "Tier-2 Trig"],
        rows,
        title=f"Exp 4C: Tier-1 Significance (Pooled p={pooled_p:.3e}), SSD & Tier-2 Check (Exp4B UNSW Trig={exp4b_t2_triggers}/10)"
    )
    print(f"Exp 4C completed in {time.time() - t0:.1f}s")
    return {"per_dataset": per_ds, "pooled_dist_p": pooled_p, "exp4b_unsw_tier2_triggers": exp4b_t2_triggers, "tau_esc": tau_esc}


def run_exp8d():
    vg.print_banner("EXP 8D: DATA-VARYING RESAMPLED GENERALIZATION (5 DATA SPLITS x 4 DATASETS)")
    t0 = time.time()
    split_seeds = [101, 202, 303, 404, 505]
    eval_seeds = [1111, 2222]  # 5 splits x 2 seeds = 10 data-varying runs per dataset (40 total)
    loader = vg.RealHFIDSLoader()
    methods = ["B4@10%", "B5@10%", "VERIGATE"]
    agg_diffs = {m: {"f1": [], "mfar": [], "bfrr": []} for m in methods}
    rows = []

    per_ds = {ds_n: {m: [] for m in methods} for ds_n in vg.CONFIG["dataset_budgets"].keys()}

    for sp_seed in split_seeds:
        ds_map = loader.load_all(vg.CONFIG["dataset_budgets"], base_seed=sp_seed)
        ckpts = v7.build_base_checkpoints(ds_map, eval_seeds)
        for ds_name, ds in ds_map.items():
            sim = vg.EvidenceStreamSimulator(ds)
            for s in eval_seeds:
                ckpt = ckpts[(ds_name, s)]
                stream = sim.generate_stream(attack_mode="evidence_fabrication", seed=s + sp_seed, num_rounds=vg.CONFIG["continual_rounds"], poison_rate=0.20)
                m0, th0, f0, scw = ckpt["model"], ckpt["theta0"], ckpt["fisher0"], ckpt["stream_cw"]
                defs = {
                    "B4@10%": vg.LossTrimERDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, probe_rate=0.10, class_weight=scw),
                    "B5@10%": vg.RONIGradFilterDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes, probe_rate=0.10, cached_anchor_stats=ckpt["anc_stats"], class_weight=scw),
                    "VERIGATE": vg.build_verigate_cached(ds, ckpt, s),
                }
                for m_name, d in defs.items():
                    vg.run_stream_defender(d, stream, s + sp_seed)
                    ev = vg.evaluate_ids(d.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                    met = vg.defender_stream_metrics(d, ev)
                    per_ds[ds_name][m_name].append(met)

    store = {"per_dataset": {}, "pooled_tests": {}}
    for ds_name, m_dict in per_ds.items():
        store["per_dataset"][ds_name] = {}
        for m_name in methods:
            ms = m_dict[m_name]
            rec = {
                "macro_f1": float(np.mean([x["macro_f1"] * 100.0 for x in ms])),
                "mfar": float(np.mean([x["mfar"] for x in ms])),
                "clean_ch_bfrr": float(np.mean([x["clean_ch_bfrr"] for x in ms])),
            }
            store["per_dataset"][ds_name][m_name] = rec
            rows.append([ds_name, m_name, f"{rec['macro_f1']:.2f}", f"{rec['mfar']:.2f}", f"{rec['clean_ch_bfrr']:.2f}"])

    # Pooled Wilcoxon across 40 data-varying runs (VG vs B4@10%, VG vs B5@10%)
    for base in ["B4@10%", "B5@10%"]:
        vg_f1 = [x["macro_f1"] * 100.0 for ds_n in per_ds for x in per_ds[ds_n]["VERIGATE"]]
        bs_f1 = [x["macro_f1"] * 100.0 for ds_n in per_ds for x in per_ds[ds_n][base]]
        vg_mfar = [x["mfar"] for ds_n in per_ds for x in per_ds[ds_n]["VERIGATE"]]
        bs_mfar = [x["mfar"] for ds_n in per_ds for x in per_ds[ds_n][base]]
        vg_bfrr = [x["clean_ch_bfrr"] for ds_n in per_ds for x in per_ds[ds_n]["VERIGATE"]]
        bs_bfrr = [x["clean_ch_bfrr"] for ds_n in per_ds for x in per_ds[ds_n][base]]
        store["pooled_tests"][base] = {
            "f1_diff": float(np.mean(np.array(vg_f1) - np.array(bs_f1))),
            "f1_p": float(stats.wilcoxon(vg_f1, bs_f1).pvalue),
            "mfar_diff": float(np.mean(np.array(vg_mfar) - np.array(bs_mfar))),
            "mfar_p": float(stats.wilcoxon(vg_mfar, bs_mfar).pvalue),
            "bfrr_diff": float(np.mean(np.array(vg_bfrr) - np.array(bs_bfrr))),
            "bfrr_p": float(stats.wilcoxon(vg_bfrr, bs_bfrr).pvalue),
        }

    vg.print_table(
        ["Dataset", "Method (5 Splits x 2)", "Macro-F1%", "MFAR%", "Clean-Ch BFRR%"],
        rows,
        title="Exp 8D: Data-Varying Resampled Generalization (40 Paired Runs)"
    )
    print("Pooled Data-Varying Wilcoxon:", json.dumps(store["pooled_tests"], indent=2))
    print(f"Exp 8D completed in {time.time() - t0:.1f}s")
    return store


def main():
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        res = json.load(f)
    loader = vg.RealHFIDSLoader()
    datasets = loader.load_all(vg.CONFIG["dataset_budgets"], base_seed=42)
    ckpts = v7.build_base_checkpoints(datasets, vg.CONFIG["seeds"])

    res["exp4c_tier2_ssd_sig"] = run_exp4c(datasets, ckpts)
    res["exp8d_data_varying_splits"] = run_exp8d()
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Saved Exp 4C & Exp 8D to", RESULTS_JSON)


if __name__ == "__main__":
    main()
