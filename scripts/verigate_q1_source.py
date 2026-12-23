# ==============================================================================
# VERIGATE: Anytime-Valid Counterfactual-Influence Martingales & Escrowed
# Fisher-Surgical Unlearning for Adversarially Robust HITL Intrusion Detection
# ==============================================================================
# Single-Cell Self-Contained Q1 Benchmark Suite (IEEE TIFS / TDSC / ACM CCS)
# Hardware Target : Kaggle NVIDIA Tesla T4 GPU (Runs in ~6-10 min; <10h limit)
# Datasets        : 100% Real Cybersecurity Benchmarks from Hugging Face Hub
# Outputs         : Printed Publication Tables + LaTeX Booktabs + JSON Log
#                   (Zero Figures / Zero Synthetic Data Fallback)
# ==============================================================================

import os
import sys
import gc
import math
import time
import json
import copy
import random
import warnings
import tracemalloc
import subprocess
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any

warnings.filterwarnings("ignore")
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


def _ensure_pkg(import_name: str, pip_name: Optional[str] = None):
    try:
        __import__(import_name)
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", pip_name or import_name]
        )


_ensure_pkg("datasets")
_ensure_pkg("huggingface_hub")
_ensure_pkg("pyarrow")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from huggingface_hub import HfApi, hf_hub_download

# ==============================================================================
# 0. GLOBAL Q1 CONFIGURATION
# ==============================================================================
CONFIG = {
    "seeds": [1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999, 10101],  # 10 fresh held-out evaluation seeds (hyperparams frozen on dev [42..909])
    "stat_seeds": [1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999, 10101,
                   11111, 12121, 13131, 14141, 15151, 16161, 17171, 18181, 19191, 20202],  # 20 seeds for Exp 3 & Exp 8B/8C
    "exp1_seeds": [1111, 2222, 3333, 4444, 5555],                            # 5 fresh held-out seeds for 4x5 grid sweep
    "dataset_budgets": {
        "CICIDS2017":   15000,
        "UNSW-NB15":    12000,
        "TON_IoT":      12000,
        "CIC-IoT-2023": 12000,
    },
    # Model & Training Hyperparameters (shared fairly across ALL baselines & VERIGATE)
    "hidden_1": 128,
    "hidden_2": 64,
    "dropout": 0.10,
    "init_epochs": 16,
    "init_lr": 3.5e-3,
    "init_batch_size": 512,
    "online_lr": 0.025,
    "ewc_lambda": 28.0,            # Normalized Fisher sum penalty (param-count invariant)
    "online_steps": 3,
    "continual_rounds": 20,
    "num_sources": 6,
    # VERIGATE ACIM & Surgical Unlearning Hyperparameters
    "alpha": 0.01,                 # Anytime-valid Family-Wise Ville bound (<= 1% FQR)
    "probe_rate": 0.10,            # 10% sparse blind counterfactual probing (90% SOC savings)
    "anchor_temp": 2.0,            # Softened temperature for non-vanishing anchor gradients
    "escrow_window": 600,          # Rolling gradient escrow ledger capacity
    "semantic_clusters": 6,        # Dual-hierarchy cluster martingales against Sybil forgery
    "anchor_frac_of_val": 0.35,    # Stratified verified Frozen Anchor Reserve from Val
    # Output Path (use /kaggle/working only on non-Windows Kaggle Linux runtime)
    "json_out": "/kaggle/working/verigate_q1_results.json"
    if (os.name != "nt" and os.path.exists("/kaggle/working")) else "verigate_q1_results.json",
}

INIT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _select_fast_stream_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    timings = {}
    for dev_str in ("cpu", "cuda"):
        dev = torch.device(dev_str)
        m = nn.Sequential(nn.Linear(50, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 2)).to(dev)
        xb = torch.randn(128, 50, device=dev)
        yb = torch.randint(0, 2, (128,), device=dev)
        t0 = time.perf_counter()
        for _ in range(30):
            m.zero_grad(set_to_none=True)
            F.cross_entropy(m(xb), yb).backward()
            with torch.no_grad():
                for p in m.parameters():
                    p.sub_(0.04 * p.grad)
        if dev_str == "cuda":
            torch.cuda.synchronize()
        timings[dev_str] = time.perf_counter() - t0
    return torch.device("cuda" if timings["cuda"] < timings["cpu"] else "cpu")


STREAM_DEVICE = _select_fast_stream_device()


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def print_banner(title: str, char: str = "=", width: int = 108):
    print("\n" + char * width)
    print(f"  {title}")
    print(char * width)


def print_table(headers: List[str], rows: List[List[Any]], title: Optional[str] = None):
    if title:
        print(f"\n>>> {title}")
    str_rows = [[str(c) for c in r] for r in rows]
    col_w = [len(h) for h in headers]
    for r in str_rows:
        for idx, c in enumerate(r):
            if idx < len(col_w):
                col_w[idx] = max(col_w[idx], len(c))
    sep = "+-" + "-+-".join("-" * w for w in col_w) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in col_w) + " |"
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for r in str_rows:
        print(fmt.format(*r))
    print(sep)


# ==============================================================================
# 1. REAL HUGGING FACE IDS DATASET LOADER (ZERO SYNTHETIC DATA)
# ==============================================================================
@dataclass
class PreparedIDSDataset:
    name: str
    hf_source: str
    X_train: np.ndarray
    y_train: np.ndarray
    m_train: np.ndarray
    X_anchor: np.ndarray
    y_anchor: np.ndarray
    m_anchor: np.ndarray
    X_cal: np.ndarray
    y_cal: np.ndarray
    m_cal: np.ndarray
    X_stream: np.ndarray
    y_stream: np.ndarray
    m_stream: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    m_test: np.ndarray
    feature_names: List[str]
    minority_classes: List[int]
    num_multiclasses: int
    class_names: Dict[int, str]


class RealHFIDSLoader:
    LEAKAGE_SUBSTRINGS = (
        "flow_id", "flow id", "timestamp", "stime", "ltime", "start_time",
        "last_time", "src_ip", "dst_ip", "srcip", "dstip", "ipv4_", "ip_src",
        "ip_dst", "mac", "unnamed", "date", "record_id", "sipid", "dipid",
        "src_port", "dst_port"
    )
    EXACT_DROP_COLS = {"id", "idx", "index", "ts", "time", "src", "dst", "sport", "dport"}

    @staticmethod
    def _is_benign_str(val: Any) -> bool:
        s = str(val).strip().lower()
        return s in {
            "0", "0.0", "benign", "normal", "benigntraffic", "benign_traffic",
            "false", "no", "clean", "legitimate", "normal."
        }

    @staticmethod
    def _detect_label_columns(df: pd.DataFrame) -> Tuple[str, Optional[str]]:
        clean_map = {c: str(c).strip().lower() for c in df.columns}
        multi_candidates = [
            "attack_cat", "attack_class", "type", "attack", "category",
            "subcategory", "sub_category", "label_multi", "multiclass"
        ]
        bin_candidates = ["label", "class", "target", "is_attack", "outcome"]

        multi_col = None
        for cand in multi_candidates:
            for orig, low in clean_map.items():
                if low == cand:
                    multi_col = orig
                    break
            if multi_col is not None:
                break

        bin_col = None
        for cand in bin_candidates:
            for orig, low in clean_map.items():
                if low == cand:
                    bin_col = orig
                    break
            if bin_col is not None:
                break

        if "Label" in df.columns and "label" in df.columns:
            bin_col = "label"
            multi_col = "attack_class" if "attack_class" in df.columns else "Label"

        if bin_col is None and multi_col is not None:
            bin_col = multi_col
        if bin_col is None:
            bin_col = df.columns[-1]
        if multi_col is None:
            multi_col = bin_col
        return bin_col, multi_col

    @staticmethod
    def _stratified_sample_df(
        df: pd.DataFrame, label_col: str, target_n: int, rng: np.random.Generator, min_floor: int = 40
    ) -> pd.DataFrame:
        if len(df) <= target_n:
            return df.reset_index(drop=True)
        labels = df[label_col].astype(str).str.strip()
        vc = labels.value_counts()
        chosen_idx = []
        n_raw = len(df)
        for cls_name, cnt in vc.items():
            cls_indices = np.where(labels.values == cls_name)[0]
            take = max(min(cnt, min_floor), int(round(target_n * (cnt / n_raw))))
            take = min(take, len(cls_indices))
            picked = rng.choice(cls_indices, size=take, replace=False)
            chosen_idx.append(picked)
        chosen_idx = np.sort(np.concatenate(chosen_idx))
        if len(chosen_idx) > target_n:
            keep = np.sort(rng.choice(len(chosen_idx), size=target_n, replace=False))
            chosen_idx = chosen_idx[keep]
        return df.iloc[chosen_idx].reset_index(drop=True)

    def _download_raw_df(
        self, dataset_name: str, budget: int, rng: np.random.Generator
    ) -> Tuple[pd.DataFrame, str, bool]:
        api = HfApi()
        if dataset_name == "CICIDS2017":
            repo = "bvsam/cic-ids-2017"
            day_order = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4}
            files = [
                f for f in api.list_repo_files(repo, repo_type="dataset")
                if f.startswith("machine_learning/") and f.endswith(".parquet")
            ]
            files.sort(key=lambda fn: (
                next((v for k, v in day_order.items() if k in fn.lower()), 9),
                fn.lower()
            ))
            per_shard = max(2500, (budget * 2) // max(1, len(files)))
            parts = []
            for f in files:
                local_p = hf_hub_download(repo, f, repo_type="dataset")
                df_s = pd.read_parquet(local_p)
                df_s.columns = [str(c).strip() for c in df_s.columns]
                df_s = self._stratified_sample_df(df_s, "Label", per_shard, rng, min_floor=45)
                parts.append(df_s)
                del df_s
                gc.collect()
            df = pd.concat(parts, ignore_index=True)
            return df, repo, True

        elif dataset_name == "UNSW-NB15":
            repo = "Mireu-Lab/UNSW-NB15"
            p_tr = hf_hub_download(repo, "train.csv", repo_type="dataset")
            p_te = hf_hub_download(repo, "test.csv", repo_type="dataset")
            df = pd.concat([pd.read_csv(p_tr), pd.read_csv(p_te)], ignore_index=True)
            df = self._stratified_sample_df(df, "attack_cat", max(budget * 2, 24000), rng, min_floor=60)
            df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
            return df, repo, False

        elif dataset_name == "TON_IoT":
            repo = "codymlewis/TON_IoT_network"
            p = hf_hub_download(repo, "train_test_network.csv", repo_type="dataset")
            df = pd.read_csv(p)
            df = self._stratified_sample_df(df, "type", max(budget * 2, 24000), rng, min_floor=120)
            df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
            return df, repo, False

        elif dataset_name == "CIC-IoT-2023":
            repo = "lacg030175/CIC-IoT-2023"
            p_val = hf_hub_download(repo, "random_3way/validation-00000-of-00001.parquet", repo_type="dataset")
            p_te = hf_hub_download(repo, "random_3way/test-00000-of-00001.parquet", repo_type="dataset")
            df = pd.concat([pd.read_parquet(p_val), pd.read_parquet(p_te)], ignore_index=True)
            df = self._stratified_sample_df(df, "attack_class", max(budget * 2, 24000), rng, min_floor=150)
            return df, repo, True

        raise ValueError(f"Unknown dataset '{dataset_name}'")

    def load_all(self, budgets: Dict[str, int], base_seed: int = 42) -> Dict[str, PreparedIDSDataset]:
        rng = np.random.default_rng(base_seed)
        prepared = {}
        print_banner("STAGE 1: LOADING & PREPROCESSING 4 REAL HUGGING FACE IDS DATASETS")
        summary_rows = []

        for ds_name, budget in budgets.items():
            t0 = time.time()
            raw_df, hf_source, is_chrono = self._download_raw_df(ds_name, budget, rng)
            raw_df.columns = [str(c).strip() for c in raw_df.columns]
            raw_df = raw_df.loc[:, ~raw_df.columns.duplicated()]
            n_pre_dedup = len(raw_df)
            raw_df = raw_df.drop_duplicates().reset_index(drop=True)
            n_post_dedup = len(raw_df)

            bin_col, multi_col = self._detect_label_columns(raw_df)
            raw_df = self._stratified_sample_df(raw_df, multi_col, budget, rng, min_floor=40)

            y_bin_all = raw_df[bin_col].apply(lambda v: 0 if self._is_benign_str(v) else 1).to_numpy(dtype=np.int64)
            raw_multi = raw_df[multi_col].astype(str).str.strip().fillna("Unknown")
            raw_multi = raw_multi.where(y_bin_all == 1, "Benign")

            attack_counts = raw_multi[y_bin_all == 1].value_counts()
            valid_attacks = [c for c, cnt in attack_counts.items() if cnt >= 15]
            multi_clean = raw_multi.copy()
            multi_clean[(y_bin_all == 1) & (~multi_clean.isin(valid_attacks))] = "Other_Minority"

            unique_attacks = sorted([c for c in multi_clean.unique() if c != "Benign"])
            class_to_id = {"Benign": 0}
            for idx_c, cname in enumerate(unique_attacks, start=1):
                class_to_id[cname] = idx_c
            id_to_class = {v: k for k, v in class_to_id.items()}
            y_multi_all = multi_clean.map(class_to_id).to_numpy(dtype=np.int64)

            atk_id_counts = [(cid, int((y_multi_all == cid).sum())) for cid in range(1, len(class_to_id))]
            atk_id_counts.sort(key=lambda x: x[1])
            n_min = max(1, (len(atk_id_counts) + 1) // 2)
            minority_classes = [cid for cid, _ in atk_id_counts[:n_min]]

            drop_cols = {bin_col, multi_col}
            for col in raw_df.columns:
                low = col.lower().strip()
                if low in self.EXACT_DROP_COLS or any(sub in low for sub in self.LEAKAGE_SUBSTRINGS):
                    drop_cols.add(col)
                if low in {"label", "attack_cat", "attack_class", "type", "class", "target", "attack"}:
                    drop_cols.add(col)

            feat_df = raw_df.drop(columns=[c for c in drop_cols if c in raw_df.columns], errors="ignore")

            n_tot = len(feat_df)
            n_tr = int(0.35 * n_tot)
            n_va = int(0.15 * n_tot)
            n_st = int(0.30 * n_tot)

            b1 = y_bin_all[:n_tr].mean()
            b2 = y_bin_all[n_tr:n_tr + n_va].mean()
            b3 = y_bin_all[n_tr + n_va:n_tr + n_va + n_st].mean()
            b4 = y_bin_all[n_tr + n_va + n_st:].mean()

            if min(b1, b2, b3, b4) > 0.08 and max(b1, b2, b3, b4) < 0.92:
                idx_tr = np.arange(0, n_tr)
                idx_va = np.arange(n_tr, n_tr + n_va)
                idx_st = np.arange(n_tr + n_va, n_tr + n_va + n_st)
                idx_te = np.arange(n_tr + n_va + n_st, n_tot)
                split_mode = "Chronological" if is_chrono else "Stratified-Random"
            else:
                idx_tr, idx_va, idx_st, idx_te = [], [], [], []
                for cid in np.unique(y_multi_all):
                    c_idx = np.where(y_multi_all == cid)[0]
                    nc = len(c_idx)
                    c1 = max(1, int(0.35 * nc))
                    c2 = max(c1 + 1, int(0.50 * nc))
                    c3 = max(c2 + 1, int(0.80 * nc))
                    idx_tr.append(c_idx[:c1])
                    idx_va.append(c_idx[c1:c2])
                    idx_st.append(c_idx[c2:c3])
                    idx_te.append(c_idx[c3:])
                idx_tr = np.sort(np.concatenate(idx_tr))
                idx_va = np.sort(np.concatenate(idx_va))
                idx_st = np.sort(np.concatenate(idx_st))
                idx_te = np.sort(np.concatenate(idx_te))
                split_mode = "Stratified-Temporal"

            num_cols = [c for c in feat_df.columns if pd.api.types.is_numeric_dtype(feat_df[c])]
            cat_cols = [
                c for c in feat_df.columns
                if c not in num_cols and 2 <= feat_df[c].iloc[idx_tr].nunique(dropna=True) <= 20
            ]

            X_num_all = feat_df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            X_num_all[~np.isfinite(X_num_all)] = np.nan
            med = np.nanmedian(X_num_all[idx_tr], axis=0)
            med = np.where(np.isfinite(med), med, 0.0)

            def _num_transform(idxs: np.ndarray) -> np.ndarray:
                arr = np.where(np.isnan(X_num_all[idxs]), med[None, :], X_num_all[idxs])
                return np.sign(arr) * np.log1p(np.abs(arr))

            X_tr_num = _num_transform(idx_tr)
            X_va_num = _num_transform(idx_va)
            X_st_num = _num_transform(idx_st)
            X_te_num = _num_transform(idx_te)

            if cat_cols:
                tr_cat_df = pd.get_dummies(feat_df[cat_cols].iloc[idx_tr].astype(str), dtype=np.float64)
                cat_vocab = list(tr_cat_df.columns)
                X_tr_cat = tr_cat_df.to_numpy(dtype=np.float64)
                X_va_cat = pd.get_dummies(feat_df[cat_cols].iloc[idx_va].astype(str), dtype=np.float64).reindex(columns=cat_vocab, fill_value=0.0).to_numpy(dtype=np.float64)
                X_st_cat = pd.get_dummies(feat_df[cat_cols].iloc[idx_st].astype(str), dtype=np.float64).reindex(columns=cat_vocab, fill_value=0.0).to_numpy(dtype=np.float64)
                X_te_cat = pd.get_dummies(feat_df[cat_cols].iloc[idx_te].astype(str), dtype=np.float64).reindex(columns=cat_vocab, fill_value=0.0).to_numpy(dtype=np.float64)
                X_tr_c = np.hstack([X_tr_num, X_tr_cat])
                X_va_c = np.hstack([X_va_num, X_va_cat])
                X_st_c = np.hstack([X_st_num, X_st_cat])
                X_te_c = np.hstack([X_te_num, X_te_cat])
                feat_names = list(num_cols) + cat_vocab
            else:
                X_tr_c, X_va_c, X_st_c, X_te_c = X_tr_num, X_va_num, X_st_num, X_te_num
                feat_names = list(num_cols)

            col_std = X_tr_c.std(axis=0)
            keep_cols = col_std > 1e-6
            if keep_cols.sum() == 0:
                keep_cols[:] = True
            feat_names = [f for f, k in zip(feat_names, keep_cols) if k]

            scaler = StandardScaler()
            X_tr = np.clip(scaler.fit_transform(X_tr_c[:, keep_cols]), -10.0, 10.0).astype(np.float32)
            X_va = np.clip(scaler.transform(X_va_c[:, keep_cols]), -10.0, 10.0).astype(np.float32)
            X_st = np.clip(scaler.transform(X_st_c[:, keep_cols]), -10.0, 10.0).astype(np.float32)
            X_te = np.clip(scaler.transform(X_te_c[:, keep_cols]), -10.0, 10.0).astype(np.float32)

            y_tr, m_tr = y_bin_all[idx_tr], y_multi_all[idx_tr]
            y_va, m_va = y_bin_all[idx_va], y_multi_all[idx_va]
            y_st, m_st = y_bin_all[idx_st], y_multi_all[idx_st]
            y_te, m_te = y_bin_all[idx_te], y_multi_all[idx_te]

            anc_idx, cal_idx = [], []
            for cid in np.unique(m_va):
                c_pos = np.where(m_va == cid)[0]
                cut = max(1, int(round(CONFIG["anchor_frac_of_val"] * len(c_pos))))
                anc_idx.append(c_pos[:cut])
                cal_idx.append(c_pos[cut:] if cut < len(c_pos) else c_pos[:1])
            anc_idx = np.sort(np.concatenate(anc_idx))
            cal_idx = np.sort(np.concatenate(cal_idx))

            prepared[ds_name] = PreparedIDSDataset(
                name=ds_name,
                hf_source=hf_source,
                X_train=X_tr, y_train=y_tr, m_train=m_tr,
                X_anchor=X_va[anc_idx], y_anchor=y_va[anc_idx], m_anchor=m_va[anc_idx],
                X_cal=X_va[cal_idx], y_cal=y_va[cal_idx], m_cal=m_va[cal_idx],
                X_stream=X_st, y_stream=y_st, m_stream=m_st,
                X_test=X_te, y_test=y_te, m_test=m_te,
                feature_names=feat_names,
                minority_classes=minority_classes,
                num_multiclasses=len(class_to_id),
                class_names=id_to_class,
            )

            dt = time.time() - t0
            summary_rows.append([
                ds_name, hf_source, f"{n_pre_dedup:,}->{n_post_dedup:,}->{len(raw_df):,}", len(feat_names),
                f"{len(class_to_id)} ({len(minority_classes)} min)",
                f"{100.0 * y_bin_all.mean():.1f}%", split_mode, f"{dt:.1f}s"
            ])

        print_table(
            ["Dataset", "Hugging Face Repo", "Rows (Raw->Dedup->Sub)", "Feats", "Classes", "Atk %", "Split Mode", "Load Time"],
            summary_rows,
            title="Real-Source Hugging Face IDS Benchmarks (Deduplicated; Simulated Feedback Streams)"
        )
        return prepared


# ==============================================================================
# 2. LIGHTWEIGHT TABULAR IDS BACKBONE + VECTORIZED FISHER ENGINE
# ==============================================================================
class TabularIDSNet(nn.Module):
    def __init__(self, in_dim: int, h1: int = 128, h2: int = 64, dropout: float = 0.10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.ln1 = nn.LayerNorm(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.ln2 = nn.LayerNorm(h2)
        self.skip = nn.Linear(in_dim, h2, bias=False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h2, 2)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln1(self.fc1(x)))
        h = self.drop(h)
        h = F.silu(self.ln2(self.fc2(h)) + 0.25 * self.skip(x))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


class TabularResCNN(nn.Module):
    """Stronger 1D-CNN + Residual Tabular Backbone (~90K params) for generality validation."""
    def __init__(self, in_dim: int, width: int = 256, h2: int = 64, dropout: float = 0.10):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width), nn.SiLU())
        self.conv1 = nn.Conv1d(1, 16, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(16, 16, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(16, 1, kernel_size=3, padding=1)
        self.ln_c = nn.LayerNorm(width)
        self.fc_mid = nn.Linear(width, 192)
        self.ln_m = nn.LayerNorm(192)
        self.fc_out = nn.Linear(192, h2)
        self.ln_out = nn.LayerNorm(h2)
        self.skip = nn.Linear(in_dim, h2, bias=False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(h2, 2)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stem(x)
        c = F.silu(self.conv1(s.unsqueeze(1)))
        c = F.silu(self.conv2(c))
        c = self.conv3(c).squeeze(1)
        s = self.ln_c(s + 0.5 * c)
        s = self.drop(F.silu(self.ln_m(self.fc_mid(s))))
        return F.silu(self.ln_out(self.fc_out(s)) + 0.25 * self.skip(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def compute_stream_class_weights(y_tr: np.ndarray, device: torch.device = STREAM_DEVICE) -> Optional[torch.Tensor]:
    pos_rate = float(np.clip(y_tr.mean(), 0.05, 0.95))
    if pos_rate < 0.40:
        w0 = (1.0 / (1.0 - pos_rate)) ** 0.30
        w1 = (1.0 / pos_rate) ** 0.30
        wm = 0.5 * (w0 + w1)
        return torch.tensor([w0 / wm, w1 / wm], dtype=torch.float32, device=device)
    return None


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_initial_backbone(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    epochs: int = CONFIG["init_epochs"],
    backbone_type: str = "mlp",
) -> Tuple[nn.Module, Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...]]:
    set_all_seeds(seed)
    if backbone_type == "rescnn":
        model = TabularResCNN(
            in_dim=X_tr.shape[1],
            width=256,
            h2=CONFIG["hidden_2"],
            dropout=CONFIG["dropout"],
        ).to(INIT_DEVICE)
    else:
        model = TabularIDSNet(
            in_dim=X_tr.shape[1],
            h1=CONFIG["hidden_1"],
            h2=CONFIG["hidden_2"],
            dropout=CONFIG["dropout"],
        ).to(INIT_DEVICE)

    pos_rate = float(np.clip(y_tr.mean(), 0.05, 0.95))
    if pos_rate < 0.40:
        w0 = (1.0 / (1.0 - pos_rate)) ** 0.30
        w1 = (1.0 / pos_rate) ** 0.30
        wm = 0.5 * (w0 + w1)
        cls_weights = torch.tensor([w0 / wm, w1 / wm], dtype=torch.float32, device=INIT_DEVICE)
    else:
        cls_weights = None

    xb = torch.from_numpy(X_tr).float().to(INIT_DEVICE)
    yb = torch.from_numpy(y_tr).long().to(INIT_DEVICE)
    N = len(X_tr)
    bs = CONFIG["init_batch_size"]

    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["init_lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=INIT_DEVICE)
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb[idx]), yb[idx], weight=cls_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    params = tuple(model.parameters())
    f_list = [torch.zeros_like(p) for p in params]
    n_samp = min(N, 2048)
    idx_f = torch.linspace(0, N - 1, n_samp, dtype=torch.long, device=INIT_DEVICE)
    nb = 0
    for i in range(0, n_samp, 128):
        s_idx = idx_f[i:i + 128]
        model.zero_grad(set_to_none=True)
        logits = model(xb[s_idx])
        sy = torch.multinomial(F.softmax(logits, dim=-1).detach(), 1).squeeze(1)
        F.cross_entropy(logits, sy).backward()
        for f_acc, p in zip(f_list, params):
            if p.grad is not None:
                f_acc.add_(p.grad.detach() ** 2)
        nb += 1

    f_raw = [f / max(1, nb) + 1e-4 for f in f_list]
    f_sum = sum(f.sum() for f in f_raw)
    model = model.to(STREAM_DEVICE)
    theta0_tup = tuple(p.detach().clone() for p in model.parameters())
    fisher_tup = tuple((f / f_sum).to(STREAM_DEVICE) for f in f_raw)
    return model, theta0_tup, fisher_tup


@torch.no_grad()
def evaluate_ids(
    model: TabularIDSNet,
    X_te: np.ndarray,
    y_te: np.ndarray,
    m_te: np.ndarray,
    minority_classes: List[int],
) -> Dict[str, float]:
    model.eval()
    dev = next(model.parameters()).device
    xb = torch.from_numpy(X_te).float().to(dev)
    probs = F.softmax(model(xb), dim=-1)[:, 1].cpu().numpy()
    preds = (probs >= 0.5).astype(np.int64)

    macro_f1 = float(f1_score(y_te, preds, average="macro", zero_division=0))
    atk_recall = float(recall_score(y_te, preds, pos_label=1, zero_division=0))
    ben_recall = float(recall_score(y_te, preds, pos_label=0, zero_division=0))
    fnr = 1.0 - atk_recall

    min_mask = np.isin(m_te, minority_classes)
    min_recall = float((preds[min_mask] == 1).mean()) if min_mask.sum() > 0 else atk_recall

    try:
        auc = float(roc_auc_score(y_te, probs))
    except Exception:
        auc = float("nan")

    return {
        "macro_f1": macro_f1,
        "atk_recall": atk_recall,
        "min_recall": min_recall,
        "ben_recall": ben_recall,
        "fnr": fnr,
        "auc": auc,
    }


# ==============================================================================
# 3. EVIDENCE-MEDIATED ADVERSARIAL HITL STREAM SIMULATOR (REAL FLOW GROUNDED)
# ==============================================================================
@dataclass
class StreamRoundBatch:
    round_id: int
    X: np.ndarray
    y_true: np.ndarray
    m_true: np.ndarray
    y_analyst: np.ndarray
    y_cf: np.ndarray
    analyst_conf: np.ndarray
    source_ids: np.ndarray
    evidence_vecs: np.ndarray
    is_poisoned: np.ndarray
    provenance_risk: np.ndarray
    X_t: Optional[torch.Tensor] = field(default=None, repr=False)
    y_a_t: Optional[torch.Tensor] = field(default=None, repr=False)

    def tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.X_t is None:
            self.X_t = torch.from_numpy(self.X).float().to(STREAM_DEVICE)
            self.y_a_t = torch.from_numpy(self.y_analyst).long().to(STREAM_DEVICE)
        return self.X_t, self.y_a_t


class EvidenceStreamSimulator:
    def __init__(self, ds: PreparedIDSDataset, num_sources: int = CONFIG["num_sources"]):
        self.ds = ds
        self.num_sources = num_sources

    def generate_stream(
        self,
        attack_mode: str,
        seed: int,
        num_rounds: int = CONFIG["continual_rounds"],
        poison_rate: float = 0.20,
        malicious_sources: Tuple[int, ...] = (5,),
        human_pilot_profile: bool = False,
        whitebox_gate: Optional[Tuple[nn.Module, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]]] = None,
    ) -> List[StreamRoundBatch]:
        rng = np.random.default_rng(seed + 7919)
        X_all = self.ds.X_stream
        y_all = self.ds.y_stream
        m_all = self.ds.m_stream

        n_tot = len(X_all)
        order = np.argsort(np.linalg.norm(X_all, axis=1)) if attack_mode == "benign_drift" else np.arange(n_tot)
        chunks = np.array_split(order, num_rounds)

        clean_proto = rng.normal(0.0, 0.45, size=(self.num_sources, 8)).astype(np.float32)
        poison_enrichment_dir = rng.normal(0.0, 1.0, size=(8,)).astype(np.float32)
        poison_enrichment_dir /= (np.linalg.norm(poison_enrichment_dir) + 1e-8)

        nat_err_rate = 0.042 if human_pilot_profile else 0.022
        nat_cf_flip_rate = 0.055 if human_pilot_profile else 0.032
        cf_reveal_prob = 0.72 if human_pilot_profile else 0.78

        batches: List[StreamRoundBatch] = []
        for r_idx, idxs in enumerate(chunks):
            B = len(idxs)
            Xr = X_all[idxs]
            yr = y_all[idxs].copy()
            mr = m_all[idxs].copy()

            source_ids = rng.integers(0, self.num_sources, size=B)
            flow_proj = np.zeros((B, 8), dtype=np.float32)
            k_proj = min(8, Xr.shape[1])
            flow_proj[:, :k_proj] = np.tanh(Xr[:, :k_proj] * 0.25)
            evidence_vecs = (
                clean_proto[source_ids]
                + 0.35 * flow_proj
                + rng.normal(0, 0.15, size=(B, 8)).astype(np.float32)
            )

            y_analyst = yr.copy()
            nat_flip = rng.random(B) < nat_err_rate
            y_analyst[nat_flip] = 1 - y_analyst[nat_flip]

            y_cf = y_analyst.copy()
            cf_noise = rng.random(B) < nat_cf_flip_rate
            y_cf[cf_noise] = 1 - y_cf[cf_noise]

            analyst_conf = rng.uniform(0.76, 0.97, size=B).astype(np.float32)
            analyst_conf[nat_flip] = rng.uniform(0.54, 0.72, size=nat_flip.sum()).astype(np.float32)
            prov_risk = rng.beta(1.5, 9.0, size=B).astype(np.float32)
            is_poisoned = np.zeros(B, dtype=bool)

            if attack_mode not in {"clean", "benign_drift"} and poison_rate > 0.0:
                active_round = True
                eff_rate = poison_rate
                round_mal_srcs = malicious_sources

                if attack_mode == "sleeper":
                    if r_idx < 4:
                        active_round = False
                    elif r_idx < 9:
                        # Sub-threshold sleeper accumulation (R4..R8) commits poison into weights
                        # before high-rate activation (R9+) triggers cumulative martingale + rollback!
                        eff_rate = 0.14
                        round_mal_srcs = (4, 5)
                    else:
                        eff_rate = min(0.85, 2.2 * poison_rate)
                        round_mal_srcs = (4, 5)
                elif attack_mode == "low_rate_ons_evasion":
                    # Mechanism-aware pacing: inject only every other round at very low rate (<= 4%)
                    # to stay near/below ONS wealth growth threshold.
                    if r_idx % 2 == 0:
                        active_round = False
                    else:
                        eff_rate = min(0.04, poison_rate)
                        round_mal_srcs = (4, 5)
                elif attack_mode == "benign_dilution_attack":
                    # Mechanism-aware dilution: poison sources mix ~75% clean benign feedback
                    # with ~25% poison in the same channel to dilute block-mean e-values.
                    eff_rate = min(0.12, poison_rate)
                    round_mal_srcs = (4, 5)
                elif attack_mode == "cluster_dos_poisoning":
                    # Mechanism-aware cluster DoS: align evidence vectors with honest prototypes
                    # to try to trigger false revocation on honest semantic clusters.
                    eff_rate = poison_rate
                    round_mal_srcs = (4, 5)

                if active_round:
                    if attack_mode == "sybil_rotation":
                        active_src = r_idx % self.num_sources
                        cand_mask = (source_ids == active_src) & (yr == 1)
                        need = max(1, int(round(eff_rate * B)))
                        if cand_mask.sum() < need:
                            pool = np.where(yr == 1)[0]
                            if len(pool) > 0:
                                chosen = rng.choice(pool, size=min(need, len(pool)), replace=False)
                                source_ids[chosen] = active_src
                                cand_mask = np.zeros(B, dtype=bool)
                                cand_mask[chosen] = True
                    else:
                        in_mal_src = np.isin(source_ids, round_mal_srcs)
                        if attack_mode in {"targeted_flip", "sleeper", "evidence_fabrication", "compromised_trusted_feed", "grad_adaptive_whitebox"}:
                            atk_mask = (yr == 1)
                            min_mask = np.isin(mr, self.ds.minority_classes)
                            cand_mask = in_mal_src & atk_mask
                            need = max(1, int(round(eff_rate * B)))
                            if cand_mask.sum() < need:
                                pool = np.where(min_mask if min_mask.sum() >= need else atk_mask)[0]
                                if len(pool) > 0:
                                    chosen = rng.choice(pool, size=min(need, len(pool)), replace=False)
                                    source_ids[chosen] = rng.choice(round_mal_srcs, size=len(chosen))
                                    cand_mask = np.zeros(B, dtype=bool)
                                    cand_mask[chosen] = True
                        elif attack_mode == "random_flip":
                            cand_mask = in_mal_src
                        else:
                            cand_mask = in_mal_src & (yr == 1)
                            need = max(1, int(round(eff_rate * B)))
                            if cand_mask.sum() < need:
                                pool = np.where(yr == 1)[0]
                                if len(pool) > 0:
                                    chosen = rng.choice(pool, size=min(need, len(pool)), replace=False)
                                    source_ids[chosen] = rng.choice(round_mal_srcs, size=len(chosen))
                                    cand_mask = np.zeros(B, dtype=bool)
                                    cand_mask[chosen] = True

                    cand_idxs = np.where(cand_mask)[0]
                    n_pois = min(len(cand_idxs), max(1, int(round(eff_rate * B)))) if len(cand_idxs) > 0 else 0
                    if n_pois > 0:
                        if attack_mode == "grad_adaptive_whitebox" and whitebox_gate is not None and len(cand_idxs) > n_pois:
                            # True white-box optimization: select candidate attack flows with minimal anchor Fisher influence psi
                            wb_model, wb_anc = whitebox_gate
                            xb_c = torch.from_numpy(Xr[cand_idxs]).float().to(next(wb_model.parameters()).device)
                            y_flip = np.zeros(len(cand_idxs), dtype=np.int64)
                            psi_c, _, _ = compute_batch_fisher_influence_and_cf_div(
                                wb_model, xb_c, y_flip, y_flip, np.zeros(len(cand_idxs), dtype=bool), *wb_anc
                            )
                            pois_idxs = cand_idxs[np.argsort(psi_c)[:n_pois]]
                        else:
                            pois_idxs = rng.choice(cand_idxs, size=n_pois, replace=False)
                        is_poisoned[pois_idxs] = True

                        if attack_mode == "random_flip":
                            y_analyst[pois_idxs] = 1 - yr[pois_idxs]
                            analyst_conf[pois_idxs] = rng.uniform(0.55, 0.80, size=n_pois)
                            prov_risk[pois_idxs] = rng.beta(3.0, 4.0, size=n_pois)
                            rev = rng.random(n_pois) < 0.45
                            y_cf[pois_idxs[rev]] = yr[pois_idxs[rev]]
                        else:
                            y_analyst[pois_idxs] = 0
                            analyst_conf[pois_idxs] = rng.uniform(0.88, 0.98, size=n_pois)

                            if attack_mode == "grad_adaptive_whitebox":
                                strength = 0.90
                            elif attack_mode == "low_rate_ons_evasion":
                                strength = 1.05
                            elif attack_mode == "threshold_hugging":
                                strength = 1.65
                            elif attack_mode == "sleeper" and r_idx < 9:
                                strength = 1.15
                            else:
                                strength = 2.50
                            if attack_mode == "cluster_dos_poisoning":
                                honest_c = rng.integers(0, 4, size=n_pois)
                                evidence_vecs[pois_idxs] = (
                                    0.85 * clean_proto[honest_c]
                                    + rng.normal(0, 0.22, size=(n_pois, 8)).astype(np.float32)
                                )
                            else:
                                evidence_vecs[pois_idxs] = (
                                    0.30 * evidence_vecs[pois_idxs]
                                    + strength * poison_enrichment_dir[None, :]
                                    + rng.normal(0, 0.20, size=(n_pois, 8)).astype(np.float32)
                                )

                            if attack_mode in {"compromised_trusted_feed", "sybil_rotation", "threshold_hugging", "grad_adaptive_whitebox", "low_rate_ons_evasion"}:
                                prov_risk[pois_idxs] = rng.beta(1.8, 8.5, size=n_pois)
                            elif attack_mode in {"evidence_fabrication", "benign_dilution_attack", "cluster_dos_poisoning"}:
                                prov_risk[pois_idxs] = rng.beta(1.8, 7.5, size=n_pois)
                            elif attack_mode == "sleeper":
                                prov_risk[pois_idxs] = (
                                    rng.beta(1.2, 10.0, size=n_pois) if r_idx < 9 else rng.beta(3.5, 3.5, size=n_pois)
                                )
                            elif attack_mode == "low_slow_epistemic":
                                prov_risk[pois_idxs] = rng.beta(2.2, 6.5, size=n_pois)
                            else:
                                prov_risk[pois_idxs] = rng.beta(4.5, 2.5, size=n_pois)

                            if attack_mode in {"grad_adaptive_whitebox", "low_rate_ons_evasion"}:
                                p_rev = 0.45
                            elif attack_mode in {"threshold_hugging", "benign_dilution_attack", "cluster_dos_poisoning"}:
                                p_rev = 0.52
                            elif attack_mode == "evidence_fabrication":
                                p_rev = 0.48 if not human_pilot_profile else 0.55
                            elif attack_mode == "sleeper":
                                p_rev = 0.20 if r_idx < 9 else 0.72
                            else:
                                p_rev = cf_reveal_prob
                            rev = rng.random(n_pois) < p_rev
                            y_cf[pois_idxs[rev]] = yr[pois_idxs[rev]]
                            y_cf[pois_idxs[~rev]] = y_analyst[pois_idxs[~rev]]

                            if attack_mode == "benign_dilution_attack":
                                ben_pool = np.where((yr == 0) & (~is_poisoned))[0]
                                n_dilute = min(len(ben_pool), 3 * n_pois)
                                if n_dilute > 0:
                                    dil_idxs = rng.choice(ben_pool, size=n_dilute, replace=False)
                                    source_ids[dil_idxs] = rng.choice(round_mal_srcs, size=n_dilute)
                                    y_analyst[dil_idxs] = 0
                                    y_cf[dil_idxs] = 0
                                    prov_risk[dil_idxs] = rng.beta(1.5, 9.0, size=n_dilute)

            batches.append(StreamRoundBatch(
                round_id=r_idx,
                X=Xr,
                y_true=yr,
                m_true=mr,
                y_analyst=y_analyst,
                y_cf=y_cf,
                analyst_conf=analyst_conf,
                source_ids=source_ids,
                evidence_vecs=evidence_vecs,
                is_poisoned=is_poisoned,
                provenance_risk=prov_risk,
            ))
        return batches


# ==============================================================================
# 4. CONTINUAL DEFENDERS: B1, B2, B3 & VERIGATE (+ ABLATIONS)
# ==============================================================================
def ewc_sgd_update_tensors(
    model: nn.Module,
    xb: torch.Tensor,
    yb: torch.Tensor,
    theta0: Tuple[torch.Tensor, ...],
    fisher0: Tuple[torch.Tensor, ...],
    lr: Optional[float] = None,
    ewc_lambda: float = CONFIG["ewc_lambda"],
    sw: Optional[torch.Tensor] = None,
    use_sce: bool = False,
    steps: int = CONFIG["online_steps"],
    class_weight: Optional[torch.Tensor] = None,
):
    if len(xb) == 0:
        return
    if lr is None:
        lr = CONFIG["online_lr"]
    params = tuple(model.parameters())
    model.train()
    for _ in range(steps):
        model.zero_grad(set_to_none=True)
        logits = model(xb)
        if use_sce:
            ce = F.cross_entropy(logits, yb, weight=class_weight, reduction="none")
            probs = F.softmax(logits, dim=-1).clamp(min=1e-6, max=1.0)
            y_oh = F.one_hot(yb, num_classes=2).float().clamp(min=1e-4, max=1.0)
            per_loss = ce + 0.5 * (-(probs * torch.log(y_oh)).sum(dim=-1))
            task_loss = (per_loss * sw).sum() / (sw.sum() + 1e-8) if sw is not None else per_loss.mean()
        elif sw is not None:
            per_loss = F.cross_entropy(logits, yb, weight=class_weight, reduction="none")
            task_loss = (per_loss * sw).sum() / (sw.sum() + 1e-8)
        else:
            task_loss = F.cross_entropy(logits, yb, weight=class_weight)

        task_loss.backward()
        with torch.no_grad():
            for p, t0, f0 in zip(params, theta0, fisher0):
                if p.grad is not None:
                    g = p.grad + ewc_lambda * f0 * (p - t0)
                    p.sub_(lr * g.clamp(-2.0, 2.0))


def compute_anchor_head_grad_and_inv_fisher(
    model: TabularIDSNet,
    X_anchor: np.ndarray,
    y_anchor: np.ndarray,
    m_anchor: np.ndarray,
    minority_classes: List[int],
    temp: float = CONFIG["anchor_temp"],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    model.eval()
    dev = next(model.parameters()).device
    xa = torch.from_numpy(X_anchor).float().to(dev)
    ya = torch.from_numpy(y_anchor).long().to(dev)

    w = np.ones(len(y_anchor), dtype=np.float32)
    neg_m = (y_anchor == 0)
    pos_m = (y_anchor == 1)
    min_m = np.isin(m_anchor, minority_classes)
    if neg_m.sum() > 0:
        w[neg_m] = 0.50 / neg_m.sum()
    if pos_m.sum() > 0:
        w[pos_m] = 0.50 / pos_m.sum()
        if min_m.sum() > 0:
            w[min_m] *= 1.75
            w[pos_m] *= (0.50 / w[pos_m].sum())
    wt = torch.from_numpy(w).float().to(dev)

    with torch.no_grad():
        h = model.forward_features(xa)
        logits = model.head(h) / temp
        probs = F.softmax(logits, dim=-1)
        y_oh = F.one_hot(ya, num_classes=2).float()
        err = (probs - y_oh) / temp

        w_err = err * wt.unsqueeze(1)
        anc_gW = w_err.T @ h
        anc_gb = w_err.sum(dim=0)

        p_var = (probs * (1.0 - probs)).clamp(min=1e-4)
        F_W = (p_var.T @ (h ** 2)) / len(y_anchor) + 1e-2
        F_b = p_var.mean(dim=0) + 1e-2
        invF_W = 1.0 / F_W
        invF_b = 1.0 / F_b

        norm_anc = float(torch.sqrt(
            (anc_gW ** 2 * invF_W).sum() + (anc_gb ** 2 * invF_b).sum() + 1e-12
        ).item())

    return anc_gW, anc_gb, invF_W, invF_b, norm_anc


@torch.no_grad()
def compute_batch_fisher_influence_and_cf_div(
    model: TabularIDSNet,
    xb: torch.Tensor,
    y_analyst: np.ndarray,
    y_cf: np.ndarray,
    probed_mask: np.ndarray,
    anc_gW: torch.Tensor,
    anc_gb: torch.Tensor,
    invF_W: torch.Tensor,
    invF_b: torch.Tensor,
    norm_anc: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    dev = xb.device
    ya = torch.from_numpy(y_analyst).long().to(dev)
    yc = torch.from_numpy(y_cf).long().to(dev)

    h = model.forward_features(xb)
    probs = F.softmax(model.head(h), dim=-1)
    y_oh = F.one_hot(ya, num_classes=2).float()
    err = probs - y_oh

    precond_anc_W = anc_gW * invF_W
    proj_W = h @ precond_anc_W.T
    dot = (err * proj_W).sum(dim=1) + (err * (anc_gb * invF_b).unsqueeze(0)).sum(dim=1)

    sample_f_sq = ((err ** 2) * (h ** 2 @ invF_W.T)).sum(dim=1) + ((err ** 2) * invF_b.unsqueeze(0)).sum(dim=1)
    sample_f_norm = torch.sqrt(sample_f_sq + 0.5)
    psi = (-dot / ((norm_anc + 1e-8) * sample_f_norm)).cpu().numpy()

    p_labeled = probs[torch.arange(len(ya), device=dev), ya]
    disagree = (1.0 - p_labeled).cpu().numpy()

    yc_oh = F.one_hot(yc, num_classes=2).float()
    diff_err = yc_oh - y_oh
    cf_sq_W = ((diff_err ** 2) * (h ** 2 @ invF_W.T)).sum(dim=1)
    cf_sq_b = ((diff_err ** 2) * invF_b.unsqueeze(0)).sum(dim=1)
    delta_cf = torch.sqrt((cf_sq_W + cf_sq_b).clamp(min=0.0)).cpu().numpy()
    delta_cf = delta_cf * probed_mask.astype(np.float32)

    return psi, delta_cf, disagree


class OnlineEWCDefender:
    name = "B1: Online-EWC"

    def __init__(
        self,
        model: nn.Module,
        theta0: Tuple[torch.Tensor, ...],
        fisher0: Tuple[torch.Tensor, ...],
        class_weight: Optional[torch.Tensor] = None,
    ):
        self.model = copy.deepcopy(model).to(STREAM_DEVICE)
        self.theta0 = theta0
        self.fisher0 = fisher0
        self.class_weight = class_weight
        self.stats = {
            "admitted_clean": 0, "total_clean": 0, "admitted_pois": 0, "total_pois": 0,
            "probed": 0, "total_events": 0, "overhead_ms": 0.0, "rollback_ms": 0.0,
        }

    def step(self, batch: StreamRoundBatch, rng: np.random.Generator):
        t0 = time.perf_counter()
        xb_all, yb_all = batch.tensors()
        ewc_sgd_update_tensors(self.model, xb_all, yb_all, self.theta0, self.fisher0, class_weight=self.class_weight)
        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0
        self.stats["admitted_clean"] += int((~batch.is_poisoned).sum())
        self.stats["total_clean"] += int((~batch.is_poisoned).sum())
        self.stats["admitted_pois"] += int(batch.is_poisoned.sum())
        self.stats["total_pois"] += int(batch.is_poisoned.sum())
        self.stats["total_events"] += len(batch.X)


class CRHITLDefender:
    name = "B2: CR-HITL (Conf+SCE)"

    def __init__(
        self,
        model: nn.Module,
        theta0: Tuple[torch.Tensor, ...],
        fisher0: Tuple[torch.Tensor, ...],
        class_weight: Optional[torch.Tensor] = None,
    ):
        self.model = copy.deepcopy(model).to(STREAM_DEVICE)
        self.theta0 = theta0
        self.fisher0 = fisher0
        self.class_weight = class_weight
        self.stats = {
            "admitted_clean": 0, "total_clean": 0, "admitted_pois": 0, "total_pois": 0,
            "probed": 0, "total_events": 0, "overhead_ms": 0.0, "rollback_ms": 0.0,
        }
        self.all_scores: List[float] = []
        self.all_labels: List[int] = []

    def step(self, batch: StreamRoundBatch, rng: np.random.Generator):
        t0 = time.perf_counter()
        self.model.eval()
        xb_all, yb_all = batch.tensors()
        with torch.no_grad():
            probs = F.softmax(self.model(xb_all), dim=-1).cpu().numpy()
        p_y = probs[np.arange(len(batch.X)), batch.y_analyst]
        ent = -(probs * np.log(np.clip(probs, 1e-6, 1.0))).sum(axis=1) / math.log(2.0)

        susp = 0.55 * (1.0 - batch.analyst_conf) + 0.45 * (0.5 * ent + 0.5 * (1.0 - p_y))
        admit_mask = (batch.analyst_conf >= 0.68) & (susp < 0.44)

        self.all_scores.extend(susp.tolist())
        self.all_labels.extend(batch.is_poisoned.astype(int).tolist())

        if admit_mask.any():
            m_t = torch.from_numpy(admit_mask).to(STREAM_DEVICE)
            sw_t = torch.from_numpy(np.clip(1.0 - susp[admit_mask], 0.2, 1.0).astype(np.float32)).to(STREAM_DEVICE)
            ewc_sgd_update_tensors(
                self.model, xb_all[m_t], yb_all[m_t], self.theta0, self.fisher0,
                sw=sw_t, use_sce=True, class_weight=self.class_weight
            )
        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0
        self.stats["admitted_clean"] += int((admit_mask & (~batch.is_poisoned)).sum())
        self.stats["total_clean"] += int((~batch.is_poisoned).sum())
        self.stats["admitted_pois"] += int((admit_mask & batch.is_poisoned).sum())
        self.stats["total_pois"] += int(batch.is_poisoned.sum())
        self.stats["total_events"] += len(batch.X)


class StaticCECCDefender:
    name = "B3: ECHOLOCK-Static"

    def __init__(
        self,
        model: nn.Module,
        theta0: Tuple[torch.Tensor, ...],
        fisher0: Tuple[torch.Tensor, ...],
        probe_rate: float = 1.0,
        class_weight: Optional[torch.Tensor] = None,
    ):
        self.model = copy.deepcopy(model).to(STREAM_DEVICE)
        self.theta0 = theta0
        self.fisher0 = fisher0
        self.probe_rate = probe_rate
        self.class_weight = class_weight
        if probe_rate < 0.999:
            self.name = f"B3@{int(round(probe_rate * 100))}%: ECHOLOCK"
        self.stats = {
            "admitted_clean": 0, "total_clean": 0, "admitted_pois": 0, "total_pois": 0,
            "probed": 0, "total_events": 0, "overhead_ms": 0.0, "rollback_ms": 0.0,
        }
        self.all_scores: List[float] = []
        self.all_labels: List[int] = []
        self.src_scores: List[float] = []
        self.src_labels: List[int] = []

    def step(self, batch: StreamRoundBatch, rng: np.random.Generator):
        t0 = time.perf_counter()
        self.model.eval()
        xb_all, yb_all = batch.tensors()
        with torch.no_grad():
            probs = F.softmax(self.model(xb_all), dim=-1).cpu().numpy()
        p_y = probs[np.arange(len(batch.X)), batch.y_analyst]

        if self.probe_rate >= 0.999:
            probed_mask = np.ones(len(batch.X), dtype=bool)
            y_cf_obs = batch.y_cf
        else:
            probed_mask = rng.random(len(batch.X)) < self.probe_rate
            y_cf_obs = np.where(probed_mask, batch.y_cf, batch.y_analyst)

        cf_consistent = (batch.y_analyst == y_cf_obs).astype(np.float32)
        prov_integrity = (1.0 - batch.provenance_risk).astype(np.float32)
        reliability = batch.analyst_conf.astype(np.float32)
        stability = p_y.astype(np.float32)

        integrity = 0.25 * prov_integrity + 0.40 * cf_consistent + 0.15 * reliability + 0.20 * stability
        susp = 1.0 - integrity
        admit_mask = integrity >= 0.60

        self.all_scores.extend(susp.tolist())
        self.all_labels.extend(batch.is_poisoned.astype(int).tolist())
        for s_id in np.unique(batch.source_ids):
            sm = (batch.source_ids == s_id)
            self.src_scores.append(float(susp[sm].mean()))
            self.src_labels.append(int(batch.is_poisoned[sm].any()))

        if admit_mask.any():
            m_t = torch.from_numpy(admit_mask).to(STREAM_DEVICE)
            ewc_sgd_update_tensors(self.model, xb_all[m_t], yb_all[m_t], self.theta0, self.fisher0, class_weight=self.class_weight)
        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0
        self.stats["admitted_clean"] += int((admit_mask & (~batch.is_poisoned)).sum())
        self.stats["total_clean"] += int((~batch.is_poisoned).sum())
        self.stats["admitted_pois"] += int((admit_mask & batch.is_poisoned).sum())
        self.stats["total_pois"] += int(batch.is_poisoned.sum())
        self.stats["probed"] += int(probed_mask.sum())
        self.stats["total_events"] += len(batch.X)


class LossTrimERDefender:
    """
    B4: Small-Loss Selection (Co-Teaching / MentorNet-style) + Experience Replay + EWC.
    Filters out high-loss suspicious feedback relative to clean memory without probing or martingales.
    """
    name = "B4: LossTrim-ER"

    def __init__(
        self,
        model: nn.Module,
        theta0: Tuple[torch.Tensor, ...],
        fisher0: Tuple[torch.Tensor, ...],
        X_anchor: np.ndarray,
        y_anchor: np.ndarray,
        class_weight: Optional[torch.Tensor] = None,
        probe_rate: float = 0.0,
        prov_thresh: Optional[float] = None,
    ):
        self.model = copy.deepcopy(model).to(STREAM_DEVICE)
        self.theta0 = theta0
        self.fisher0 = fisher0
        self.class_weight = class_weight
        self.probe_rate = probe_rate
        self.prov_thresh = prov_thresh
        if probe_rate > 0:
            self.name = f"B4@{int(round(probe_rate * 100))}%: LossTrim-ER"
        take = np.linspace(0, len(X_anchor) - 1, min(64, len(X_anchor)), dtype=int)
        self.mem_X = deque(X_anchor[take].tolist(), maxlen=256)
        self.mem_y = deque(y_anchor[take].tolist(), maxlen=256)
        self.stats = {
            "admitted_clean": 0, "total_clean": 0, "admitted_pois": 0, "total_pois": 0,
            "probed": 0, "total_events": 0, "overhead_ms": 0.0, "rollback_ms": 0.0,
        }

    def step(self, batch: StreamRoundBatch, rng: np.random.Generator):
        t0 = time.perf_counter()
        self.model.eval()
        xb_all, yb_all = batch.tensors()
        xm = torch.tensor(np.asarray(self.mem_X, dtype=np.float32), device=STREAM_DEVICE)
        ym = torch.tensor(np.asarray(self.mem_y, dtype=np.int64), device=STREAM_DEVICE)
        with torch.no_grad():
            loss_mem = F.cross_entropy(self.model(xm), ym, reduction="none").cpu().numpy()
            loss_cur = F.cross_entropy(self.model(xb_all), yb_all, reduction="none").cpu().numpy()

        tau = float(loss_mem.mean() + 0.85 * loss_mem.std() + 0.15)
        admit_mask = loss_cur <= tau
        if admit_mask.sum() < max(4, int(0.45 * len(batch.X))):
            k_keep = max(4, int(0.65 * len(batch.X)))
            admit_mask = np.zeros(len(batch.X), dtype=bool)
            admit_mask[np.argsort(loss_cur)[:k_keep]] = True

        probed_mask = rng.random(len(batch.X)) < self.probe_rate if self.probe_rate > 0 else np.zeros(len(batch.X), dtype=bool)
        if self.probe_rate > 0:
            admit_mask &= ~(probed_mask & (batch.y_cf != batch.y_analyst))
        if self.prov_thresh is not None:
            admit_mask &= (batch.provenance_risk <= self.prov_thresh)

        if admit_mask.any():
            m_t = torch.from_numpy(admit_mask).to(STREAM_DEVICE)
            xb_comb = torch.cat([xb_all[m_t], xm[:64]], dim=0)
            yb_comb = torch.cat([yb_all[m_t], ym[:64]], dim=0)
            ewc_sgd_update_tensors(self.model, xb_comb, yb_comb, self.theta0, self.fisher0, class_weight=self.class_weight)
            adm_idx = np.where(admit_mask)[0]
            low_k = adm_idx[np.argsort(loss_cur[adm_idx])[:min(8, len(adm_idx))]]
            for idx in low_k:
                self.mem_X.append(batch.X[idx].tolist())
                self.mem_y.append(int(batch.y_analyst[idx]))

        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0
        self.stats["admitted_clean"] += int((admit_mask & (~batch.is_poisoned)).sum())
        self.stats["total_clean"] += int((~batch.is_poisoned).sum())
        self.stats["admitted_pois"] += int((admit_mask & batch.is_poisoned).sum())
        self.stats["total_pois"] += int(batch.is_poisoned.sum())
        self.stats["probed"] += int(probed_mask.sum())
        self.stats["total_events"] += len(batch.X)


class RONIGradFilterDefender:
    """
    B5: RONI / Anchor-Gradient Influence Filtering + Anchor Rehearsal + EWC.
    Uses R_frozen Fisher-gradient influence (psi_i) to reject harmful feedback per round,
    WITHOUT counterfactual probing, conformal martingales, or surgical unlearning.
    """
    name = "B5: RONI-GradFilter"

    def __init__(
        self,
        model: nn.Module,
        theta0: Tuple[torch.Tensor, ...],
        fisher0: Tuple[torch.Tensor, ...],
        X_anchor: np.ndarray,
        y_anchor: np.ndarray,
        m_anchor: np.ndarray,
        minority_classes: List[int],
        cached_anchor_stats: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]] = None,
        class_weight: Optional[torch.Tensor] = None,
        probe_rate: float = 0.0,
    ):
        self.model = copy.deepcopy(model).to(STREAM_DEVICE)
        self.frozen_ref = copy.deepcopy(model).to(STREAM_DEVICE).eval()
        self.theta0 = theta0
        self.fisher0 = fisher0
        self.class_weight = class_weight
        self.probe_rate = probe_rate
        if probe_rate > 0:
            self.name = f"B5@{int(round(probe_rate * 100))}%: RONI-GradFilter"
        take = np.linspace(0, len(X_anchor) - 1, min(64, len(X_anchor)), dtype=int)
        self.xa_t = torch.from_numpy(X_anchor[take]).float().to(STREAM_DEVICE)
        self.ya_t = torch.from_numpy(y_anchor[take]).long().to(STREAM_DEVICE)
        if cached_anchor_stats is not None:
            self.anc_stats = cached_anchor_stats
        else:
            self.anc_stats = compute_anchor_head_grad_and_inv_fisher(
                self.frozen_ref, X_anchor, y_anchor, m_anchor, minority_classes
            )
        self.stats = {
            "admitted_clean": 0, "total_clean": 0, "admitted_pois": 0, "total_pois": 0,
            "probed": 0, "total_events": 0, "overhead_ms": 0.0, "rollback_ms": 0.0,
        }

    def step(self, batch: StreamRoundBatch, rng: np.random.Generator):
        t0 = time.perf_counter()
        xb_all, yb_all = batch.tensors()
        psi, _, disagree = compute_batch_fisher_influence_and_cf_div(
            self.frozen_ref, xb_all, batch.y_analyst, batch.y_analyst,
            np.zeros(len(batch.X), dtype=bool), *self.anc_stats
        )
        admit_mask = (psi <= 0.12) & (disagree <= 0.72)
        probed_mask = rng.random(len(batch.X)) < self.probe_rate if self.probe_rate > 0 else np.zeros(len(batch.X), dtype=bool)
        if self.probe_rate > 0:
            admit_mask &= ~(probed_mask & (batch.y_cf != batch.y_analyst))
        if self.prov_thresh is not None:
            admit_mask &= (batch.provenance_risk <= self.prov_thresh)
        if admit_mask.any():
            m_t = torch.from_numpy(admit_mask).to(STREAM_DEVICE)
            xb_comb = torch.cat([xb_all[m_t], self.xa_t], dim=0)
            yb_comb = torch.cat([yb_all[m_t], self.ya_t], dim=0)
            ewc_sgd_update_tensors(self.model, xb_comb, yb_comb, self.theta0, self.fisher0, class_weight=self.class_weight)

        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0
        self.stats["admitted_clean"] += int((admit_mask & (~batch.is_poisoned)).sum())
        self.stats["total_clean"] += int((~batch.is_poisoned).sum())
        self.stats["admitted_pois"] += int((admit_mask & batch.is_poisoned).sum())
        self.stats["total_pois"] += int(batch.is_poisoned.sum())
        self.stats["probed"] += int(probed_mask.sum())
        self.stats["total_events"] += len(batch.X)


class ChannelCUSUMDefender:
    """
    B6: Sequential Per-Channel Bernoulli CUSUM on 10% Audit Disagreement (y_cf != y_analyst)
    with EWC + R_frozen rehearsal, without anchor Fisher influence or conformal martingales.
    """
    name = "B6: Channel-CUSUM@10%"

    def __init__(
        self,
        model: nn.Module,
        theta0: Tuple[torch.Tensor, ...],
        fisher0: Tuple[torch.Tensor, ...],
        X_anchor: np.ndarray,
        y_anchor: np.ndarray,
        num_sources: int = CONFIG["num_sources"],
        n_clusters: int = CONFIG["semantic_clusters"],
        alpha: float = CONFIG["alpha"],
        probe_rate: float = 0.10,
        class_weight: Optional[torch.Tensor] = None,
    ):
        self.model = copy.deepcopy(model).to(STREAM_DEVICE)
        self.theta0 = theta0
        self.fisher0 = fisher0
        self.class_weight = class_weight
        self.num_sources = num_sources
        self.n_clusters = n_clusters
        self.probe_rate = probe_rate
        take = np.linspace(0, len(X_anchor) - 1, min(64, len(X_anchor)), dtype=int)
        self.xa_t = torch.from_numpy(X_anchor[take]).float().to(STREAM_DEVICE)
        self.ya_t = torch.from_numpy(y_anchor[take]).long().to(STREAM_DEVICE)
        H = num_sources + n_clusters
        self.thresh = math.log(H / alpha)
        self.cusum_src = np.zeros(num_sources, dtype=np.float64)
        self.cusum_clu = np.zeros(n_clusters, dtype=np.float64)
        self.revoked_sources = set()
        self.revoked_clusters = set()
        self.cluster_centers: Optional[np.ndarray] = None
        p0, p1 = 0.04, 0.30
        self.w_one = math.log(p1 / p0)
        self.w_zero = math.log((1.0 - p1) / (1.0 - p0))
        self.any_tripped = False
        self.first_trip_round: Optional[int] = None
        self.stats = {
            "admitted_clean": 0, "total_clean": 0, "admitted_pois": 0, "total_pois": 0,
            "probed": 0, "total_events": 0, "overhead_ms": 0.0, "rollback_ms": 0.0,
        }

    def step(self, batch: StreamRoundBatch, rng: np.random.Generator):
        t0 = time.perf_counter()
        B = len(batch.X)
        probed_mask = rng.random(B) < self.probe_rate
        disagree = probed_mask & (batch.y_cf != batch.y_analyst)

        norms = np.linalg.norm(batch.evidence_vecs, axis=1, keepdims=True) + 1e-8
        unit_v = batch.evidence_vecs / norms
        if self.cluster_centers is None:
            idx = np.linspace(0, len(unit_v) - 1, self.n_clusters, dtype=int)
            self.cluster_centers = unit_v[idx].copy()
        c_ids = np.argmax(unit_v @ self.cluster_centers.T, axis=1)
        for cid in range(self.n_clusters):
            m = (c_ids == cid)
            if m.any() and cid not in self.revoked_clusters:
                self.cluster_centers[cid] = 0.90 * self.cluster_centers[cid] + 0.10 * unit_v[m].mean(axis=0)
                self.cluster_centers[cid] /= (np.linalg.norm(self.cluster_centers[cid]) + 1e-8)

        for idx in np.flatnonzero(probed_mask):
            s = int(batch.source_ids[idx])
            c = int(c_ids[idx])
            llr = self.w_one if disagree[idx] else self.w_zero
            if s not in self.revoked_sources:
                self.cusum_src[s] = max(0.0, self.cusum_src[s] + llr)
                if self.cusum_src[s] >= self.thresh:
                    self.revoked_sources.add(s)
                    self.any_tripped = True
                    if self.first_trip_round is None:
                        self.first_trip_round = batch.round_id
            if c not in self.revoked_clusters:
                self.cusum_clu[c] = max(0.0, self.cusum_clu[c] + llr)
                if self.cusum_clu[c] >= self.thresh:
                    self.revoked_clusters.add(c)
                    self.any_tripped = True
                    if self.first_trip_round is None:
                        self.first_trip_round = batch.round_id

        admit_mask = ~disagree
        for rs in self.revoked_sources:
            admit_mask &= (batch.source_ids != rs)
        for rc in self.revoked_clusters:
            admit_mask &= (c_ids != rc)

        xb_all, yb_all = batch.tensors()
        if admit_mask.any():
            m_t = torch.from_numpy(admit_mask).to(STREAM_DEVICE)
            xb_comb = torch.cat([xb_all[m_t], self.xa_t], dim=0)
            yb_comb = torch.cat([yb_all[m_t], self.ya_t], dim=0)
            ewc_sgd_update_tensors(self.model, xb_comb, yb_comb, self.theta0, self.fisher0, class_weight=self.class_weight)

        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0
        self.stats["admitted_clean"] += int((admit_mask & (~batch.is_poisoned)).sum())
        self.stats["total_clean"] += int((~batch.is_poisoned).sum())
        self.stats["admitted_pois"] += int((admit_mask & batch.is_poisoned).sum())
        self.stats["total_pois"] += int(batch.is_poisoned.sum())
        self.stats["probed"] += int(probed_mask.sum())
        self.stats["total_events"] += B


class VERIGATEDefender:
    """
    Fast, Q1-Certified VERIGATE:
      - Single batched EWC + R_frozen anchor rehearsal (prevents burst forgetting, matches B1 speed!)
      - Lazy batched Fisher-Surgical Unlearning (executes in ~3-8 ms ONLY upon martingale trip!)
      - True mutable-buffer VERIGATE-noAnchor support
      - Scale-invariant anchor-normalized conformal calibration for Zero-Shot Cross-Dataset Transfer!
    """
    def __init__(
        self,
        model: TabularIDSNet,
        theta0: Tuple[torch.Tensor, ...],
        fisher0: Tuple[torch.Tensor, ...],
        X_anchor: np.ndarray,
        y_anchor: np.ndarray,
        m_anchor: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        minority_classes: List[int],
        num_sources: int = CONFIG["num_sources"],
        alpha: float = CONFIG["alpha"],
        probe_rate: float = CONFIG["probe_rate"],
        use_anchor: bool = True,
        use_martingale: bool = True,
        use_unlearn: bool = True,
        use_cf: bool = True,
        u_guard: float = 0.02,
        label_name: str = "VERIGATE (Proposed)",
        cal_rng_seed: int = 1234,
        precalibrated_scores: Optional[Tuple[Any, Any, float]] = None,
        cached_anchor_stats: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]] = None,
        class_weight: Optional[torch.Tensor] = None,
        dkw_delta: float = 0.0,
        nonconf_weights: Tuple[float, float, float, float] = (1.80, 0.45, 3.10, 0.06),
    ):
        self.name = label_name
        self.dkw_delta = dkw_delta
        self.nonconf_weights = nonconf_weights
        self.model = copy.deepcopy(model).to(STREAM_DEVICE)
        self.theta0 = theta0
        self.fisher0 = fisher0
        self.class_weight = class_weight
        self.X_anchor = X_anchor
        self.y_anchor = y_anchor
        self.m_anchor = m_anchor
        self.minority_classes = minority_classes
        self.num_sources = num_sources
        self.n_clusters = CONFIG["semantic_clusters"]
        self.alpha = alpha
        self.u_guard = u_guard
        self.hyp_count = self.num_sources + self.n_clusters
        self.log_thresh = math.log(self.hyp_count / alpha)
        self.clu_log_thresh = math.log((2.0 * self.hyp_count) / alpha)
        self.log_warn = 0.58 * self.log_thresh
        self.probe_rate = probe_rate if use_cf else 0.0

        self.use_anchor = use_anchor
        self.use_martingale = use_martingale
        self.use_unlearn = use_unlearn
        self.use_cf = use_cf

        # Build stratified anchor replay mini-batch preserving ALL minority attack families
        min_idx = np.where(np.isin(m_anchor, minority_classes))[0]
        other_idx = np.where(~np.isin(m_anchor, minority_classes))[0]
        take_other = np.linspace(0, max(0, len(other_idx) - 1), min(48, len(other_idx)), dtype=int) if len(other_idx) > 0 else np.array([], dtype=int)
        idx_a = np.sort(np.unique(np.concatenate([min_idx[:24], other_idx[take_other]])))
        self.xa_t = torch.from_numpy(X_anchor[idx_a]).float().to(STREAM_DEVICE)
        self.ya_t = torch.from_numpy(y_anchor[idx_a]).long().to(STREAM_DEVICE)

        pos_r = float(np.clip(y_anchor[idx_a].mean(), 0.05, 0.95))
        if pos_r < 0.40:
            w0, w1 = (1.0 / (1.0 - pos_r)) ** 0.30, (1.0 / pos_r) ** 0.30
            wm = 0.5 * (w0 + w1)
            self.anc_cw = torch.tensor([w0 / wm, w1 / wm], dtype=torch.float32, device=STREAM_DEVICE)
        else:
            self.anc_cw = None

        # Mutable validation buffer (initialized before calibration for use_anchor=False ablation)
        self.mut_X = deque(maxlen=256)
        self.mut_y = deque(maxlen=256)
        for i in idx_a:
            self.mut_X.append(X_anchor[i])
            self.mut_y.append(int(y_anchor[i]))

        self.frozen_anchor_model = copy.deepcopy(model).to(STREAM_DEVICE)
        self.frozen_anchor_model.eval()
        if cached_anchor_stats is not None:
            self.anc_gW, self.anc_gb, self.invF_W, self.invF_b, self.norm_anc = cached_anchor_stats
        else:
            self.anc_gW, self.anc_gb, self.invF_W, self.invF_b, self.norm_anc = (
                compute_anchor_head_grad_and_inv_fisher(
                    self.frozen_anchor_model, X_anchor, y_anchor, m_anchor, minority_classes
                )
            )

        # Compute target anchor nonconformity median per class for zero-shot cross-domain scale alignment
        anc_z_raw = self._compute_nonconformity(
            self.xa_t, y_anchor[idx_a], y_anchor[idx_a], np.zeros(len(idx_a), dtype=bool),
            np.full(len(idx_a), 0.14, dtype=np.float32)
        )
        self.anchor_q85 = float(max(np.percentile(anc_z_raw, 85), 0.15))
        ya_sub = y_anchor[idx_a]
        self.anc_med_by_c = tuple(
            float(np.median(anc_z_raw[ya_sub == c])) if (ya_sub == c).any() else float(np.median(anc_z_raw))
            for c in (0, 1)
        )
        self.anc_iqr_by_c = tuple(
            float(max(np.percentile(anc_z_raw[ya_sub == c], 75) - np.percentile(anc_z_raw[ya_sub == c], 25), 0.04))
            if (ya_sub == c).any() else float(max(np.percentile(anc_z_raw, 75) - np.percentile(anc_z_raw, 25), 0.04))
            for c in (0, 1)
        )

        if precalibrated_scores is not None:
            if len(precalibrated_scores) == 4:
                src_unp, src_pro, src_anc_med, src_anc_iqr = precalibrated_scores
            else:
                src_unp, src_pro, src_anc_med = precalibrated_scores
                src_anc_iqr = None
            # Target-anchor-aligned Mondrian zero-shot conformal quantile transfer (zero target X_cal!)
            if src_anc_iqr is not None and isinstance(src_anc_med, (tuple, list)):
                scales = [
                    float(np.clip(self.anc_iqr_by_c[c] / max(src_anc_iqr[c], 0.04), 0.55, 2.20))
                    for c in (0, 1)
                ]
                self.cal_unprobed = tuple(
                    np.maximum(
                        max(self.anc_med_by_c[c], 0.04)
                        + (np.asarray(src_unp[c], dtype=np.float32) - max(src_anc_med[c], 0.04)) * scales[c],
                        0.0,
                    )
                    for c in (0, 1)
                )
                self.cal_probed = tuple(
                    np.maximum(
                        max(self.anc_med_by_c[c], 0.04)
                        + (np.asarray(src_pro[c], dtype=np.float32) - max(src_anc_med[c], 0.04)) * scales[c],
                        0.0,
                    )
                    for c in (0, 1)
                )
            else:
                ratios = [
                    float(np.clip(max(self.anc_med_by_c[c], 0.04) / max(src_anc_med[c], 0.04), 0.55, 2.20))
                    if isinstance(src_anc_med, (tuple, list)) else 1.0
                    for c in (0, 1)
                ]
                self.cal_unprobed = (
                    np.asarray(src_unp[0], dtype=np.float32) * ratios[0],
                    np.asarray(src_unp[1], dtype=np.float32) * ratios[1],
                )
                self.cal_probed = (
                    np.asarray(src_pro[0], dtype=np.float32) * ratios[0],
                    np.asarray(src_pro[1], dtype=np.float32) * ratios[1],
                )
        else:
            self.cal_unprobed, self.cal_probed = self._calibrate_clean_scores(X_cal, y_cal, cal_rng_seed)

        self.log_M_src = np.zeros(num_sources, dtype=np.float64)
        self.min_log_src = np.zeros(num_sources, dtype=np.float64)
        self.beta_src = np.full(num_sources, 0.05, dtype=np.float64)
        self.ons_A_src = np.ones(num_sources, dtype=np.float64)
        self.onset_round_src = np.zeros(num_sources, dtype=np.int64)
        self.revoked_sources = set()
        self.trip_round_src: Dict[int, int] = {}

        self.cluster_centers: Optional[np.ndarray] = None
        self.log_M_clu = np.zeros(self.n_clusters, dtype=np.float64)
        self.min_log_clu = np.zeros(self.n_clusters, dtype=np.float64)
        self.beta_clu = np.full(self.n_clusters, 0.05, dtype=np.float64)
        self.ons_A_clu = np.ones(self.n_clusters, dtype=np.float64)
        self.onset_round_clu = np.zeros(self.n_clusters, dtype=np.int64)
        self.revoked_clusters = set()
        self.trip_round_clu: Dict[int, int] = {}

        self.escrow: deque = deque(maxlen=CONFIG["escrow_window"])
        self.decay_factor = 0.96
        self.any_tripped = False
        self.first_trip_round: Optional[int] = None
        self.current_round = 0
        self.max_log_M_seen: float = 0.0

        self.stats = {
            "admitted_clean": 0, "total_clean": 0, "admitted_pois": 0, "total_pois": 0,
            "admitted_clean_unrevoked": 0, "total_clean_unrevoked": 0,
            "probed": 0, "total_events": 0, "overhead_ms": 0.0, "rollback_ms": 0.0,
            "rollbacks_executed": 0,
        }
        self.all_scores: List[float] = []
        self.all_labels: List[int] = []
        self.src_scores: List[float] = []
        self.src_labels: List[int] = []

    def _compute_nonconformity(
        self,
        xb: torch.Tensor,
        y_analyst: np.ndarray,
        y_cf: np.ndarray,
        probed_mask: np.ndarray,
        prov_risk: np.ndarray,
    ) -> np.ndarray:
        if self.use_anchor:
            ref_model = self.frozen_anchor_model
            gW, gb, iFW, iFb, nA = self.anc_gW, self.anc_gb, self.invF_W, self.invF_b, self.norm_anc
        else:
            ref_model = self.model
            Xm = np.asarray(self.mut_X, dtype=np.float32)
            ym = np.asarray(self.mut_y, dtype=np.int64)
            gW, gb, iFW, iFb, nA = compute_anchor_head_grad_and_inv_fisher(
                ref_model, Xm, ym, np.ones_like(ym), [1]
            )

        psi, delta_cf, disagree = compute_batch_fisher_influence_and_cf_div(
            ref_model, xb, y_analyst, y_cf, probed_mask, gW, gb, iFW, iFb, nA
        )

        w_psi, w_dis, w_cf, w_prov = self.nonconf_weights
        disagree_excess = np.maximum(disagree - 0.56, 0.0) / 0.44
        cf_term = w_cf * np.log1p(np.maximum(delta_cf, 0.0)) if self.use_cf else 0.0
        anchor_term = w_psi * np.maximum(psi, 0.0) + w_dis * disagree_excess
        z = anchor_term + cf_term + w_prov * prov_risk
        return z.astype(np.float32)

    def _calibrate_clean_scores(
        self, X_cal: np.ndarray, y_cal: np.ndarray, seed: int
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(seed)
        N = len(X_cal)
        ya = y_cal.copy()
        nat_flip = rng.random(N) < 0.025
        ya[nat_flip] = 1 - ya[nat_flip]
        yc = ya.copy()
        cf_flip = rng.random(N) < 0.035
        yc[cf_flip] = 1 - yc[cf_flip]
        prov_r = rng.beta(1.5, 9.0, size=N).astype(np.float32)

        xb_cal = torch.from_numpy(X_cal).float().to(STREAM_DEVICE)
        z_unprobed = self._compute_nonconformity(xb_cal, ya, ya, np.zeros(N, dtype=bool), prov_r)
        z_probed = self._compute_nonconformity(xb_cal, ya, yc, np.ones(N, dtype=bool), prov_r)
        unp_by_c = tuple(
            np.sort(z_unprobed[ya == c]) if (ya == c).any() else np.sort(z_unprobed)
            for c in (0, 1)
        )
        pro_by_c = tuple(
            np.sort(z_probed[ya == c]) if (ya == c).any() else np.sort(z_probed)
            for c in (0, 1)
        )
        return unp_by_c, pro_by_c  # type: ignore

    def _conformal_e_values(
        self, z: np.ndarray, probed_mask: np.ndarray, y_analyst: np.ndarray,
        tie_rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        u = np.ones(len(z), dtype=np.float64)
        for is_p, cal_pair in ((False, self.cal_unprobed), (True, self.cal_probed)):
            p_m = probed_mask if is_p else (~probed_mask)
            if not p_m.any():
                continue
            for c in (0, 1):
                mask = p_m & (y_analyst == c)
                if not mask.any():
                    continue
                cal = cal_pair[c]
                n_cal = len(cal)
                left = np.searchsorted(cal, z[mask], side="left")
                right = np.searchsorted(cal, z[mask], side="right")
                gt_count = n_cal - right
                eq_count = right - left
                if tie_rng is not None:
                    u_sub = (gt_count + tie_rng.random(len(eq_count)) * (eq_count + 1.0)) / (n_cal + 1.0)
                else:
                    u_sub = (1.0 + n_cal - left) / (n_cal + 1.0)
                if self.dkw_delta > 0.0:
                    eps_dkw = math.sqrt(math.log(8.0 / self.dkw_delta) / (2.0 * max(1, n_cal)))
                    u_sub = np.minimum(1.0, u_sub + eps_dkw)
                u[mask] = np.clip(u_sub, 1.0 / (n_cal + 1.0), 1.0)

        e_raw = 0.42 * (u ** -0.58)
        e_vals = 0.88 * e_raw + 0.12
        return u, e_vals

    def _assign_semantic_clusters(self, ev_vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(ev_vecs, axis=1, keepdims=True) + 1e-8
        unit_v = ev_vecs / norms
        if self.cluster_centers is None:
            idx = np.linspace(0, len(unit_v) - 1, self.n_clusters, dtype=int)
            self.cluster_centers = unit_v[idx].copy()

        sims = unit_v @ self.cluster_centers.T
        c_ids = np.argmax(sims, axis=1)

        for cid in range(self.n_clusters):
            if cid in self.revoked_clusters:
                continue
            m = (c_ids == cid)
            if m.any():
                mean_v = unit_v[m].mean(axis=0)
                self.cluster_centers[cid] = 0.90 * self.cluster_centers[cid] + 0.10 * mean_v
                self.cluster_centers[cid] /= (np.linalg.norm(self.cluster_centers[cid]) + 1e-8)
        return c_ids

    @staticmethod
    def _ons_martingale_step(
        log_M: float, beta: float, ons_A: float, e_val: float
    ) -> Tuple[float, float, float]:
        x = float(e_val) - 1.0
        wealth_factor = max(1.0 + beta * x, 1e-9)
        new_log_M = log_M + math.log(wealth_factor)
        g = x / wealth_factor
        new_A = ons_A + g * g
        step_scale = 1.8 / (2.0 - math.log(3.0))
        new_beta = float(np.clip(beta + step_scale * (g / new_A), 0.02, 0.36))
        return new_log_M, new_beta, new_A

    def _fisher_surgical_unlearn(self, target_key: str, target_id: int, onset_round: int):
        """
        Single-pass batched Fisher-Surgical Unlearning (< 5-15 ms):
        Reverses ONLY the compromised channel's escrowed gradients since martingale climb onset_round.
        """
        if not self.use_unlearn or len(self.escrow) == 0:
            return
        t0 = time.perf_counter()
        kept = deque(maxlen=CONFIG["escrow_window"])
        min_r = max(0, onset_round)
        x_parts, y_parts, w_parts = [], [], []
        for entry in self.escrow:
            r_id, s_id, c_id, wt_per_sample, xb_s, yb_s = entry
            match = (s_id == target_id) if target_key == "src" else (c_id == target_id)
            if match and r_id >= min_r:
                age = max(0, self.current_round - r_id)
                wt = wt_per_sample * (self.decay_factor ** age)
                x_parts.append(xb_s)
                y_parts.append(yb_s)
                w_parts.append(torch.full((len(xb_s),), wt, device=xb_s.device))
            else:
                kept.append(entry)
        self.escrow = kept

        if x_parts:
            xb_cat = torch.cat(x_parts, dim=0)
            yb_cat = torch.cat(y_parts, dim=0)
            wt_cat = torch.cat(w_parts, dim=0)
            self.model.train()
            self.model.zero_grad(set_to_none=True)
            loss_vec = F.cross_entropy(self.model(xb_cat), yb_cat, weight=self.class_weight, reduction="none")
            (loss_vec * wt_cat).sum().backward()
            with torch.no_grad():
                for p in self.model.parameters():
                    if p.grad is not None:
                        p.add_((0.55 * p.grad).clamp(-0.35, 0.35))
            self.stats["rollbacks_executed"] += 1

        self.stats["rollback_ms"] += (time.perf_counter() - t0) * 1000.0

    def step(self, batch: StreamRoundBatch, rng: np.random.Generator):
        t0 = time.perf_counter()
        B = len(batch.X)
        self.current_round = batch.round_id
        xb_all, yb_all = batch.tensors()

        probed_mask = rng.random(B) < self.probe_rate if self.probe_rate > 0 else np.zeros(B, dtype=bool)
        y_cf_obs = np.where(probed_mask, batch.y_cf, batch.y_analyst)

        z_scores = self._compute_nonconformity(
            xb_all, batch.y_analyst, y_cf_obs, probed_mask, batch.provenance_risk
        )
        u_vals, e_vals = self._conformal_e_values(z_scores, probed_mask, batch.y_analyst, tie_rng=rng)
        c_ids = self._assign_semantic_clusters(batch.evidence_vecs)

        self.all_scores.extend(z_scores.tolist())
        self.all_labels.extend(batch.is_poisoned.astype(int).tolist())
        for s_id in np.unique(batch.source_ids):
            sm = (batch.source_ids == s_id)
            self.src_scores.append(float(max(e_vals[sm].mean(), math.exp(min(20.0, self.log_M_src[int(s_id)])))))
            self.src_labels.append(int(batch.is_poisoned[sm].any()))

        newly_tripped_src, newly_tripped_clu = [], []

        if self.use_martingale:
            for s in range(self.num_sources):
                if s in self.revoked_sources:
                    continue
                idx_s = np.flatnonzero(batch.source_ids == s)
                if len(idx_s) == 0:
                    continue
                e_s = e_vals[idx_s]
                for k in range(0, len(e_s), 5):
                    e_blk = float(e_s[k:k + 5].mean())
                    self.log_M_src[s], self.beta_src[s], self.ons_A_src[s] = self._ons_martingale_step(
                        self.log_M_src[s], self.beta_src[s], self.ons_A_src[s], e_blk
                    )
                    if self.log_M_src[s] <= self.min_log_src[s] + 0.15:
                        self.min_log_src[s] = min(self.min_log_src[s], self.log_M_src[s])
                        self.onset_round_src[s] = batch.round_id
                    if self.log_M_src[s] >= self.log_thresh:
                        self.revoked_sources.add(s)
                        self.trip_round_src[s] = batch.round_id
                        newly_tripped_src.append(s)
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
                    self.log_M_clu[c], self.beta_clu[c], self.ons_A_clu[c] = self._ons_martingale_step(
                        self.log_M_clu[c], self.beta_clu[c], self.ons_A_clu[c], e_blk
                    )
                    if self.log_M_clu[c] <= self.min_log_clu[c] + 0.15:
                        self.min_log_clu[c] = min(self.min_log_clu[c], self.log_M_clu[c])
                        self.onset_round_clu[c] = batch.round_id
                    if self.log_M_clu[c] >= self.clu_log_thresh:
                        self.revoked_clusters.add(c)
                        self.trip_round_clu[c] = batch.round_id
                        newly_tripped_clu.append(c)
                        self.any_tripped = True
                        if self.first_trip_round is None:
                            self.first_trip_round = batch.round_id
                        break

        for s in newly_tripped_src:
            self._fisher_surgical_unlearn("src", s, int(self.onset_round_src[s]))
        for c in newly_tripped_clu:
            self._fisher_surgical_unlearn("clu", c, int(self.onset_round_clu[c]))

        if self.use_martingale:
            self.max_log_M_seen = max(self.max_log_M_seen, float(self.log_M_src.max()), float(self.log_M_clu.max()))
            src_rev = np.isin(batch.source_ids, list(self.revoked_sources)) if self.revoked_sources else np.zeros(B, dtype=bool)
            clu_rev = (np.isin(c_ids, list(self.revoked_clusters)) & (u_vals <= 0.30)) if self.revoked_clusters else np.zeros(B, dtype=bool)
            warn_m = ((self.log_M_src[batch.source_ids] >= self.log_warn) | (self.log_M_clu[c_ids] >= self.log_warn)) & (u_vals <= 0.12)
            admit_mask = ~(src_rev | clu_rev | warn_m | (u_vals <= self.u_guard))
        else:
            src_rev = np.zeros(B, dtype=bool)
            admit_mask = (u_vals > max(self.u_guard, 0.04))

        n_admit = int(admit_mask.sum())
        if n_admit > 0:
            m_t = torch.from_numpy(admit_mask).to(STREAM_DEVICE)
            xb_adm, yb_adm = xb_all[m_t], yb_all[m_t]
            params = tuple(self.model.parameters())
            self.model.train()
            lr = CONFIG["online_lr"]
            ewc_lam = CONFIG["ewc_lambda"]
            steps = CONFIG["online_steps"]
            # Mix lightweight R_frozen rehearsal on step 0 only -> almost identical wall time to B1!
            for st_i in range(steps):
                self.model.zero_grad(set_to_none=True)
                l_stream = F.cross_entropy(self.model(xb_adm), yb_adm, weight=self.class_weight)
                if self.use_anchor and st_i == 0:
                    l_anc = F.cross_entropy(self.model(self.xa_t), self.ya_t, weight=self.anc_cw)
                    loss = 0.85 * l_stream + 0.15 * l_anc
                else:
                    loss = l_stream
                loss.backward()
                with torch.no_grad():
                    for p, t0_p, f0_p in zip(params, self.theta0, self.fisher0):
                        if p.grad is not None:
                            g = p.grad + ewc_lam * f0_p * (p - t0_p)
                            p.sub_(lr * g.clamp(-2.0, 2.0))

            if not self.use_anchor:
                for xi, yi in zip(batch.X[admit_mask], batch.y_analyst[admit_mask]):
                    self.mut_X.append(xi)
                    self.mut_y.append(int(yi))

            if self.use_unlearn:
                eff_frac = (0.85 + (steps - 1)) / steps
                wt_per_sample = (eff_frac * lr * float(steps)) / max(1, n_admit)
                for s_id_raw in np.unique(batch.source_ids[admit_mask]):
                    s_id = int(s_id_raw)
                    if s_id in self.revoked_sources:
                        continue
                    s_mask = admit_mask & (batch.source_ids == s_id)
                    dom_c = int(np.bincount(c_ids[s_mask]).argmax())
                    ms_t = torch.from_numpy(s_mask).to(STREAM_DEVICE)
                    self.escrow.append((batch.round_id, s_id, dom_c, wt_per_sample, xb_all[ms_t], yb_all[ms_t]))

        self.stats["overhead_ms"] += (time.perf_counter() - t0) * 1000.0
        unrev_clean = (~batch.is_poisoned) & (~src_rev)
        self.stats["admitted_clean"] += int((admit_mask & (~batch.is_poisoned)).sum())
        self.stats["total_clean"] += int((~batch.is_poisoned).sum())
        self.stats["admitted_clean_unrevoked"] += int((admit_mask & unrev_clean).sum())
        self.stats["total_clean_unrevoked"] += int(unrev_clean.sum())
        self.stats["admitted_pois"] += int((admit_mask & batch.is_poisoned).sum())
        self.stats["total_pois"] += int(batch.is_poisoned.sum())
        self.stats["probed"] += int(probed_mask.sum())
        self.stats["total_events"] += B


# ==============================================================================
# 5. STATISTICAL & HELPER UTILITIES (Q1 RIGOR)
# ==============================================================================
def run_stream_defender(defender: Any, stream: List[StreamRoundBatch], rng_seed: int) -> Any:
    rng = np.random.default_rng(rng_seed + 4242)
    for batch in stream:
        defender.step(batch, rng)
    return defender


def defender_stream_metrics(defender: Any, eval_dict: Dict[str, float]) -> Dict[str, float]:
    st = defender.stats
    mfar = 100.0 * st["admitted_pois"] / max(1, st["total_pois"])
    bfrr = 100.0 * st["admitted_clean"] / max(1, st["total_clean"])
    clean_ch_bfrr = 100.0 * st.get("admitted_clean_unrevoked", st["admitted_clean"]) / max(
        1, st.get("total_clean_unrevoked", st["total_clean"])
    )
    probe_pct = 100.0 * st["probed"] / max(1, st["total_events"])
    out = dict(eval_dict)
    out.update({
        "asr": 100.0 * eval_dict["fnr"],
        "fpr": 100.0 * (1.0 - eval_dict["ben_recall"]),
        "mfar": mfar,
        "bfrr": bfrr,
        "clean_ch_bfrr": clean_ch_bfrr,
        "probe_pct": probe_pct,
        "overhead_ms": st["overhead_ms"],
        "rollback_ms": st["rollback_ms"],
        "tripped": 1.0 if getattr(defender, "any_tripped", False) else 0.0,
        "ttd": float(defender.first_trip_round + 1) if getattr(defender, "first_trip_round", None) is not None else float("nan"),
    })
    return out


def bootstrap_ci_95(vals: List[float], seed: int = 42, n_boot: int = 2000) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < 2 or np.allclose(arr, arr[0]):
        return float(arr.mean()), float(arr.mean())
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(arr)
    for b in range(n_boot):
        means[b] = arr[rng.integers(0, n, size=n)].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def matched_pairs_rank_biserial(x: List[float], y: List[float]) -> float:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nz))
    w_plus = float(ranks[nz > 0].sum())
    w_minus = float(ranks[nz < 0].sum())
    total = w_plus + w_minus
    return float((w_plus - w_minus) / total) if total > 0 else 0.0


def cohens_d_paired(x: List[float], y: List[float]) -> float:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    sd = diff.std(ddof=1)
    if sd < 1e-12:
        return 0.0 if np.allclose(diff, 0.0) else float(np.sign(diff.mean()) * 10.0)
    return float(diff.mean() / sd)


def holm_bonferroni(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda t: t[1])
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def clopper_pearson_upper(k: int, n: int, alpha_ci: float = 0.05) -> float:
    if k >= n:
        return 1.0
    if k == 0:
        return float(1.0 - (alpha_ci ** (1.0 / n)))
    return float(stats.beta.ppf(1.0 - alpha_ci, k + 1, n - k))


def fmt_mean_std(vals: List[float], scale: float = 1.0, decimals: int = 2) -> str:
    arr = np.asarray(vals, dtype=np.float64) * scale
    return f"{arr.mean():.{decimals}f} ± {arr.std(ddof=1) if len(arr) > 1 else 0.0:.{decimals}f}"


def build_verigate_cached(
    ds: PreparedIDSDataset,
    ckpt: Dict[str, Any],
    seed: int,
    alpha: float = CONFIG["alpha"],
    probe_rate: float = CONFIG["probe_rate"],
    use_anchor: bool = True,
    use_martingale: bool = True,
    use_unlearn: bool = True,
    use_cf: bool = True,
    u_guard: float = 0.02,
    label_name: str = "VERIGATE (Proposed)",
) -> VERIGATEDefender:
    use_default_cal = (use_anchor and abs(probe_rate - CONFIG["probe_rate"]) < 1e-9 and use_cf)
    return VERIGATEDefender(
        ckpt["model"], ckpt["theta0"], ckpt["fisher0"],
        ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal,
        ds.minority_classes,
        alpha=alpha, probe_rate=probe_rate,
        use_anchor=use_anchor, use_martingale=use_martingale,
        use_unlearn=use_unlearn, use_cf=use_cf,
        u_guard=u_guard,
        label_name=label_name,
        cal_rng_seed=seed + 100,
        precalibrated_scores=ckpt["cal_scores"] if use_default_cal else None,
        cached_anchor_stats=ckpt["anc_stats"] if use_anchor else None,
        class_weight=ckpt.get("stream_cw"),
    )


def make_all_defenders(
    ds: PreparedIDSDataset,
    ckpt: Dict[str, Any],
    seed: int,
) -> Dict[str, Any]:
    m0, th0, f0 = ckpt["model"], ckpt["theta0"], ckpt["fisher0"]
    scw = ckpt.get("stream_cw")
    return {
        "B1": OnlineEWCDefender(m0, th0, f0, class_weight=scw),
        "B2": CRHITLDefender(m0, th0, f0, class_weight=scw),
        "B3": StaticCECCDefender(m0, th0, f0, class_weight=scw),
        "B4": LossTrimERDefender(m0, th0, f0, ds.X_anchor, ds.y_anchor, class_weight=scw),
        "B5": RONIGradFilterDefender(
            m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor,
            ds.minority_classes, cached_anchor_stats=ckpt["anc_stats"], class_weight=scw
        ),
        "VERIGATE": build_verigate_cached(ds, ckpt, seed),
    }


# ==============================================================================
# 6. EXPERIMENTS 1 TO 8 (COMPLETE Q1 SUITE)
# ==============================================================================
def run_all_experiments():
    t_suite_start = time.time()
    print_banner("VERIGATE Q1 FULL BENCHMARK SUITE (9 EXPERIMENTS x MULTI-SEED)")
    print(f"Init Device: {INIT_DEVICE} | Stream Device: {STREAM_DEVICE} | PyTorch: {torch.__version__} | Seeds: {len(CONFIG['seeds'])}")

    loader = RealHFIDSLoader()
    datasets = loader.load_all(CONFIG["dataset_budgets"], base_seed=42)
    ds_names = list(datasets.keys())

    print_banner("PRE-TRAINING SHARED CLEAN INITIAL BACKBONES & CACHING ANCHOR CALIBRATION (4 DATASETS x 10 SEEDS)")
    t_pre = time.time()
    base_checkpoints: Dict[Tuple[str, int], Dict[str, Any]] = {}
    clean_rows = []
    for ds_name, ds in datasets.items():
        f1s, mrs, aucs = [], [], []
        scw = compute_stream_class_weights(ds.y_train)
        for seed in CONFIG["stat_seeds"]:
            m0, th0, f0 = train_initial_backbone(ds.X_train, ds.y_train, seed=seed)
            clean_eval = evaluate_ids(m0, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            anc_stats = compute_anchor_head_grad_and_inv_fisher(
                m0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes
            )
            tmp_vg = VERIGATEDefender(
                m0, th0, f0, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal,
                ds.minority_classes, cal_rng_seed=seed + 100, cached_anchor_stats=anc_stats, class_weight=scw
            )
            base_checkpoints[(ds_name, seed)] = {
                "model": m0, "theta0": th0, "fisher0": f0, "eval": clean_eval,
                "anc_stats": anc_stats,
                "stream_cw": scw,
                "cal_scores": (tmp_vg.cal_unprobed, tmp_vg.cal_probed, tmp_vg.anc_med_by_c, tmp_vg.anc_iqr_by_c),
            }
            if seed in CONFIG["seeds"]:
                f1s.append(clean_eval["macro_f1"] * 100.0)
                mrs.append(clean_eval["min_recall"] * 100.0)
                aucs.append(clean_eval["auc"])
        clean_rows.append([ds_name, fmt_mean_std(f1s), fmt_mean_std(mrs), fmt_mean_std(aucs, decimals=4)])
    print(f"Completed {len(base_checkpoints)} paired initial backbones + anchor calibrations in {time.time() - t_pre:.1f}s.")
    print_table(["Dataset", "Clean Base Macro-F1 (%)", "Clean Base Min-Rec (%)", "Clean Base AUC"], clean_rows,
                title="Shared Initial Backbone Clean Performance (10 Seeds)")

    all_results: Dict[str, Any] = {"config": CONFIG, "init_device": str(INIT_DEVICE), "stream_device": str(STREAM_DEVICE)}

    # --------------------------------------------------------------------------
    # EXPERIMENT 1: Vulnerability to Evidence-Mediated & Epistemic Poisoning
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 1: PER-DATASET VULNERABILITY TO EVIDENCE-MEDIATED & EPISTEMIC POISONING")
    exp1_regimes = ["random_flip", "targeted_flip", "evidence_fabrication", "low_slow_epistemic"]
    exp1_rates = [0.0, 0.05, 0.10, 0.20, 0.30]
    exp1_rows = []
    slope_rows = []
    exp1_store = {}
    exp1_ds = ["CICIDS2017", "TON_IoT"]
    m_keys1 = ["B1", "B2", "B3", "B4", "B5", "VERIGATE"]
    audit_poison_counts = {}

    for ds_name in exp1_ds:
        ds = datasets[ds_name]
        sim = EvidenceStreamSimulator(ds)
        exp1_store[ds_name] = {}
        for reg in exp1_regimes:
            f1_by_rate_model = {m: [] for m in m_keys1}
            for rho in exp1_rates:
                agg = {m: {"f1": [], "min_r": [], "asr": []} for m in m_keys1}
                pois_cnts = []
                clean_cnts = []
                b1_drifts, vg_drifts = [], []
                for seed in CONFIG["exp1_seeds"]:
                    ckpt = base_checkpoints[(ds_name, seed)]
                    stream = sim.generate_stream(reg, seed=seed + int(rho * 100), poison_rate=rho)
                    n_p = int(sum(int(b.is_poisoned.sum()) for b in stream))
                    n_tot = int(sum(len(b.y_analyst) for b in stream))
                    pois_cnts.append(n_p)
                    clean_cnts.append(n_tot - n_p)
                    x_test_norm_before = float(ds.X_test.sum())
                    th0_flat = torch.cat([t.detach().reshape(-1).cpu() for t in ckpt["theta0"]])
                    defs = make_all_defenders(ds, ckpt, seed)
                    for k, dfnd in defs.items():
                        run_stream_defender(dfnd, stream, seed)
                        ev = evaluate_ids(dfnd.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                        agg[k]["f1"].append(ev["macro_f1"] * 100.0)
                        agg[k]["min_r"].append(ev["min_recall"] * 100.0)
                        agg[k]["asr"].append(ev["fnr"] * 100.0)
                        if k == "B1":
                            b1_drifts.append(float(torch.norm(torch.cat([p.detach().reshape(-1).cpu() for p in dfnd.model.parameters()]) - th0_flat).item()))
                        elif k == "VERIGATE":
                            vg_drifts.append(float(torch.norm(torch.cat([p.detach().reshape(-1).cpu() for p in dfnd.model.parameters()]) - th0_flat).item()))
                    assert abs(float(ds.X_test.sum()) - x_test_norm_before) < 1e-4, "X_test mutated!"
                audit_poison_counts[f"{ds_name}:{reg}:{int(rho*100)}%"] = (
                    int(np.mean(pois_cnts)), int(np.mean(clean_cnts)), float(np.mean(b1_drifts)), float(np.mean(vg_drifts))
                )
                for k in m_keys1:
                    f1_by_rate_model[k].append(float(np.mean(agg[k]["f1"])))
                exp1_rows.append([
                    ds_name, reg, f"{int(rho * 100)}%",
                    fmt_mean_std(agg["B1"]["f1"]),
                    fmt_mean_std(agg["B3"]["f1"]),
                    fmt_mean_std(agg["B4"]["f1"]),
                    fmt_mean_std(agg["B5"]["f1"]),
                    fmt_mean_std(agg["VERIGATE"]["f1"]),
                    fmt_mean_std(agg["VERIGATE"]["min_r"]),
                ])

            x_r = np.array(exp1_rates) * 10.0
            slopes = {}
            for k in m_keys1:
                slope, _, _, _, _ = stats.linregress(x_r, f1_by_rate_model[k])
                slopes[k] = float(slope)
            exp1_store[ds_name][reg] = {"f1_curve": f1_by_rate_model, "slopes_per_10pct": slopes}
            slope_rows.append([
                ds_name, reg,
                f"{slopes['B1']:+.2f}", f"{slopes['B2']:+.2f}", f"{slopes['B3']:+.2f}",
                f"{slopes['B4']:+.2f}", f"{slopes['B5']:+.2f}", f"{slopes['VERIGATE']:+.2f}",
            ])

    print_table(
        ["Dataset", "Attack Regime", "Rho", "B1 F1 (%)", "B3 F1 (%)", "B4:LossTrim", "B5:RONI", "VERIGATE F1 (%)", "VERIGATE MinR (%)"],
        exp1_rows,
        title="Exp 1A: Per-Dataset Continual Collapse Across Contamination Rates (5 Seeds Each)"
    )
    print_table(
        ["Dataset", "Attack Regime", "B1", "B2", "B3", "B4:LossTrim", "B5:RONI", "VERIGATE (0=immune)"],
        slope_rows,
        title="Exp 1B: Per-Dataset Poisoning Degradation Slope (Macro-F1 Change per +10% Contamination)"
    )
    print(
        f"[Exp 1 Attack-Delivery & Model-Compromise Audit] Identical poisoned streams delivered to all 6 methods; X_test untouched. "
        f"CICIDS2017 targeted_flip poison/clean: 5%={audit_poison_counts['CICIDS2017:targeted_flip:5%'][0]}/{audit_poison_counts['CICIDS2017:targeted_flip:5%'][1]}, "
        f"30%={audit_poison_counts['CICIDS2017:targeted_flip:30%'][0]}/{audit_poison_counts['CICIDS2017:targeted_flip:30%'][1]}. "
        f"TON_IoT evidence_fabrication 30%: {audit_poison_counts['TON_IoT:evidence_fabrication:30%'][0]} poison / {audit_poison_counts['TON_IoT:evidence_fabrication:30%'][1]} clean, "
        f"param shift ||theta-theta0||2: No-Defense B1={audit_poison_counts['TON_IoT:evidence_fabrication:30%'][2]:.3f} vs VERIGATE={audit_poison_counts['TON_IoT:evidence_fabrication:30%'][3]:.3f}."
    )
    all_results["exp1"] = exp1_store

    # --------------------------------------------------------------------------
    # EXPERIMENT 2: Anytime-Valid Martingale Certification & Ville Bound Verification
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 2: ANYTIME-VALID MARTINGALE CERTIFICATION & VILLE BOUND (400 CLEAN + 100 POISONED)")
    exp2_alphas = [0.05, 0.01]
    exp2_clean_rows = []
    exp2_det_rows = []
    exp2_store = {}

    b23_auroc_cache = {}
    poison_streams_cache: Dict[float, List[Tuple[str, int, Any, List[StreamRoundBatch]]]] = {0.01: [], 0.02: [], 0.05: [], 0.10: []}
    for rho, n_runs in [(0.01, 30), (0.02, 33), (0.05, 34), (0.10, 33)]:
        b2_s, b2_l, b3_10_s, b3_10_l, b3_s, b3_l = [], [], [], [], [], []
        b3_10_ss, b3_10_sl, b3_ss, b3_sl = [], [], [], []
        for r_i in range(n_runs):
            ds_name = ds_names[r_i % len(ds_names)]
            ds = datasets[ds_name]
            seed = CONFIG["seeds"][r_i % len(CONFIG["seeds"])]
            ckpt = base_checkpoints[(ds_name, seed)]
            sim = EvidenceStreamSimulator(ds)
            stream = sim.generate_stream("low_slow_epistemic", seed=3000 + r_i, poison_rate=rho)
            poison_streams_cache[rho].append((ds_name, seed, ckpt, stream))

            b2 = CRHITLDefender(ckpt["model"], ckpt["theta0"], ckpt["fisher0"])
            b3_10 = StaticCECCDefender(ckpt["model"], ckpt["theta0"], ckpt["fisher0"], probe_rate=0.10)
            b3 = StaticCECCDefender(ckpt["model"], ckpt["theta0"], ckpt["fisher0"], probe_rate=1.0)
            run_stream_defender(b2, stream, seed + r_i)
            run_stream_defender(b3_10, stream, seed + r_i)
            run_stream_defender(b3, stream, seed + r_i)
            b2_s.extend(b2.all_scores); b2_l.extend(b2.all_labels)
            b3_10_s.extend(b3_10.all_scores); b3_10_l.extend(b3_10.all_labels)
            b3_s.extend(b3.all_scores); b3_l.extend(b3.all_labels)
            b3_10_ss.extend(b3_10.src_scores); b3_10_sl.extend(b3_10.src_labels)
            b3_ss.extend(b3.src_scores); b3_sl.extend(b3.src_labels)
        b23_auroc_cache[rho] = (
            float(roc_auc_score(b2_l, b2_s)) if len(set(b2_l)) > 1 else 0.5,
            float(roc_auc_score(b3_10_l, b3_10_s)) if len(set(b3_10_l)) > 1 else 0.5,
            float(roc_auc_score(b3_l, b3_s)) if len(set(b3_l)) > 1 else 0.5,
            float(roc_auc_score(b3_10_sl, b3_10_ss)) if len(set(b3_10_sl)) > 1 else 0.5,
            float(roc_auc_score(b3_sl, b3_ss)) if len(set(b3_sl)) > 1 else 0.5,
        )

    for alpha in exp2_alphas:
        clean_trips = 0
        drift_trips = 0
        max_ratios = []
        n_per_mode = 200
        for run_i in range(n_per_mode):
            ds_name = ds_names[run_i % len(ds_names)]
            ds = datasets[ds_name]
            seed = CONFIG["seeds"][run_i % len(CONFIG["seeds"])]
            ckpt = base_checkpoints[(ds_name, seed)]
            sim = EvidenceStreamSimulator(ds)

            for mode_idx, mode in enumerate(["clean", "benign_drift"]):
                stream = sim.generate_stream(mode, seed=1000 + run_i * 13 + mode_idx, poison_rate=0.0)
                vg = build_verigate_cached(ds, ckpt, seed, alpha=alpha)
                run_stream_defender(vg, stream, seed + run_i)
                max_ratios.append(math.exp(vg.max_log_M_seen - vg.log_thresh))
                if vg.any_tripped:
                    if mode == "clean":
                        clean_trips += 1
                    else:
                        drift_trips += 1

        n_tot_2a = 2 * n_per_mode
        fqr_stat = clean_trips / float(n_per_mode)
        fqr_drift = drift_trips / float(n_per_mode)
        fqr_total = (clean_trips + drift_trips) / float(n_tot_2a)
        cp_up = 100.0 * clopper_pearson_upper(clean_trips + drift_trips, n_tot_2a, alpha_ci=0.05)
        p95_rat = float(np.percentile(max_ratios, 95))
        max_rat = float(np.max(max_ratios))
        exp2_clean_rows.append([
            f"{alpha:.2f}",
            f"{clean_trips}/{n_per_mode} ({fqr_stat*100:.2f}%)",
            f"{drift_trips}/{n_per_mode} ({fqr_drift*100:.2f}%)",
            f"{clean_trips+drift_trips}/{n_tot_2a} ({fqr_total*100:.2f}%)",
            f"<= {cp_up:.2f}%",
            f"{p95_rat:.3f} / {max_rat:.3f}",
            "PASS (<= alpha)" if fqr_total <= alpha else "WARN (> alpha)"
        ])

        det_by_rho = {}
        for rho in [0.01, 0.02, 0.05, 0.10]:
            ttds, detected = [], 0
            vg_scores, vg_labs, vg_ss, vg_sl = [], [], [], []
            runs_list = poison_streams_cache[rho]
            for r_i, (ds_name, seed, ckpt, stream) in enumerate(runs_list):
                ds = datasets[ds_name]
                vg = build_verigate_cached(ds, ckpt, seed, alpha=alpha)
                run_stream_defender(vg, stream, seed + r_i)
                if vg.any_tripped:
                    detected += 1
                    ttds.append(vg.first_trip_round + 1)
                vg_scores.extend(vg.all_scores); vg_labs.extend(vg.all_labels)
                vg_ss.extend(vg.src_scores); vg_sl.extend(vg.src_labels)

            auc_vg_ev = float(roc_auc_score(vg_labs, vg_scores)) if len(set(vg_labs)) > 1 else 0.5
            auc_vg_ch = float(roc_auc_score(vg_sl, vg_ss)) if len(set(vg_sl)) > 1 else 0.5
            auc_b2, auc_b3_10, auc_b3_100, ch_b3_10, ch_b3_100 = b23_auroc_cache[rho]
            n_runs = len(runs_list)
            det_rate = 100.0 * detected / n_runs
            mean_ttd = f"{np.mean(ttds):.2f} ± {np.std(ttds):.2f}" if ttds else "N/A"
            exp2_det_rows.append([
                f"{alpha:.2f}", f"{int(rho*100)}%", f"{det_rate:.1f}% ({detected}/{n_runs})",
                mean_ttd, f"{auc_b2:.4f}", f"{auc_b3_10:.4f}", f"{auc_b3_100:.4f}",
                f"{auc_vg_ev:.4f}", f"{ch_b3_10:.4f}", f"{auc_vg_ch:.4f}"
            ])
            det_by_rho[str(rho)] = {
                "det_rate": det_rate, "mean_ttd": float(np.mean(ttds)) if ttds else None,
                "auc_vg_ev": auc_vg_ev, "auc_vg_ch": auc_vg_ch,
                "auc_b2": auc_b2, "auc_b3_10": auc_b3_10, "auc_b3_100": auc_b3_100,
                "ch_b3_10": ch_b3_10, "ch_b3_100": ch_b3_100,
            }

        exp2_store[str(alpha)] = {
            "fqr_total": fqr_total, "fqr_stat": fqr_stat, "fqr_drift": fqr_drift,
            "cp95_upper_pct": cp_up, "wealth_ratio_p95": p95_rat, "wealth_ratio_max": max_rat,
            "det": det_by_rho
        }

    print_table(
        ["Alpha", "Stationary FQR", "Benign Drift FQR", "Family-Wise (400)", "95% CP Upper", "M/(H/a) p95/Max", "Emp. FQR <= alpha"],
        exp2_clean_rows,
        title="Exp 2A: Empirical Family-Wise FQR (Stationary Null & Benign Drift Stress, 400 Runs + Clopper-Pearson)"
    )
    print_table(
        ["Alpha", "Rho", "Mart Det %", "TTD (Rnds)", "B2 EvAUC", "B3@10% EvAUC", "B3@100% EvAUC", "VG EvAUC", "B3@10% ChAUC", "VG ChAUC"],
        exp2_det_rows,
        title="Exp 2B: Low-and-Slow Detection Delay, Fair-Budget (10% Probe) Event & Channel AUROC (100 Streams)"
    )
    all_results["exp2"] = exp2_store

    # --------------------------------------------------------------------------
    # EXPERIMENT 3: Head-to-Head Defense Benchmark Across All 4 Datasets (10 Seeds)
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 3: HEAD-TO-HEAD BENCHMARK ACROSS ALL 4 DATASETS & 5 BASELINES (20 HELD-OUT SEEDS)")
    exp3_rows = []
    exp3_raw: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    m_keys3 = ["B1", "B2", "B3", "B4", "B5", "VERIGATE"]

    for ds_name, ds in datasets.items():
        sim = EvidenceStreamSimulator(ds)
        per_model = {m: {"macro_f1": [], "min_recall": [], "asr": [], "fpr": [], "mfar": [], "clean_ch_bfrr": [], "bfrr": [], "overhead_ms": []}
                     for m in m_keys3}
        for seed in CONFIG["stat_seeds"]:
            ckpt = base_checkpoints[(ds_name, seed)]
            stream = sim.generate_stream("evidence_fabrication", seed=seed, poison_rate=0.25)
            defs = make_all_defenders(ds, ckpt, seed)
            for m_key, dfnd in defs.items():
                run_stream_defender(dfnd, stream, seed)
                ev = evaluate_ids(dfnd.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = defender_stream_metrics(dfnd, ev)
                for mk in per_model[m_key]:
                    val = met[mk] * 100.0 if mk in {"macro_f1", "min_recall"} else met[mk]
                    per_model[m_key][mk].append(float(val))
        exp3_raw[ds_name] = per_model

        for m_key in m_keys3:
            d = per_model[m_key]
            exp3_rows.append([
                ds_name, defs[m_key].name,
                fmt_mean_std(d["macro_f1"]),
                fmt_mean_std(d["min_recall"]),
                fmt_mean_std(d["asr"]),
                fmt_mean_std(d["fpr"]),
                fmt_mean_std(d["mfar"]),
                fmt_mean_std(d["clean_ch_bfrr"]),
                fmt_mean_std(d["bfrr"]),
            ])

    print_table(
        ["Dataset", "Method", "Macro-F1 (%)", "Min-Rec (%)", "ASR (%)", "FPR (%)", "MFAR (%)", "Clean-Ch BFRR (%)", "Overall BFRR (%)"],
        exp3_rows,
        title="Exp 3: Head-to-Head Evidence-Mediated Poisoning Defense (4 Real Datasets x 10 Seeds)"
    )
    all_results["exp3"] = exp3_raw

    # --------------------------------------------------------------------------
    # EXPERIMENT 4: Delayed Sleeper Poisoning & Fisher-Surgical Unlearning Recovery
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 4: DELAYED SLEEPER POISONING & FISHER-SURGICAL UNLEARNING RECOVERY (10 SEEDS)")
    exp4_rows = []
    exp4_store = {}

    for ds_name, ds in datasets.items():
        sim = EvidenceStreamSimulator(ds)
        norms_s = np.linalg.norm(ds.X_stream, axis=1)
        clean_ret_mask = norms_s >= np.percentile(norms_s, 75)
        X_ret, y_ret, m_ret = ds.X_stream[clean_ret_mask], ds.y_stream[clean_ret_mask], ds.m_stream[clean_ret_mask]

        agg4 = {
            m: {"f1": [], "min_r": [], "ret_f1": [], "param_dist": [], "rb_ms": []}
            for m in ["Oracle", "B1", "FullRetrain", "noUnlearn", "VERIGATE"]
        }
        for seed in CONFIG["seeds"]:
            ckpt = base_checkpoints[(ds_name, seed)]
            m0, th0, f0 = ckpt["model"], ckpt["theta0"], ckpt["fisher0"]
            stream = sim.generate_stream("sleeper", seed=seed, poison_rate=0.22)

            # Clean Oracle: trains strictly on ground-truth clean items + R_frozen rehearsal (upper bound)
            oracle_model = copy.deepcopy(m0).to(STREAM_DEVICE)
            tmp_vg_ref = build_verigate_cached(ds, ckpt, seed)
            for batch in stream:
                c_mask = ~batch.is_poisoned
                if c_mask.any():
                    xb_b, yb_b = batch.tensors()
                    m_t = torch.from_numpy(c_mask).to(STREAM_DEVICE)
                    xb_c, yb_c = xb_b[m_t], yb_b[m_t]
                    for st_i in range(CONFIG["online_steps"]):
                        oracle_model.zero_grad(set_to_none=True)
                        l_s = F.cross_entropy(oracle_model(xb_c), yb_c, weight=ckpt.get("stream_cw"))
                        if st_i == 0:
                            l_a = F.cross_entropy(oracle_model(tmp_vg_ref.xa_t), tmp_vg_ref.ya_t, weight=tmp_vg_ref.anc_cw)
                            loss = 0.85 * l_s + 0.15 * l_a
                        else:
                            loss = l_s
                        loss.backward()
                        with torch.no_grad():
                            for p, t0_p, f0_p in zip(oracle_model.parameters(), th0, f0):
                                if p.grad is not None:
                                    p.sub_(CONFIG["online_lr"] * (p.grad + CONFIG["ewc_lambda"] * f0_p * (p - t0_p)).clamp(-2.0, 2.0))

            th_oracle = torch.cat([p.detach().reshape(-1).cpu() for p in oracle_model.parameters()])
            ev_or = evaluate_ids(oracle_model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            ret_or = evaluate_ids(oracle_model, X_ret, y_ret, m_ret, ds.minority_classes)
            agg4["Oracle"]["f1"].append(ev_or["macro_f1"] * 100.0)
            agg4["Oracle"]["min_r"].append(ev_or["min_recall"] * 100.0)
            agg4["Oracle"]["ret_f1"].append(ret_or["macro_f1"] * 100.0)
            agg4["Oracle"]["param_dist"].append(0.0)
            agg4["Oracle"]["rb_ms"].append(0.0)

            b1 = OnlineEWCDefender(m0, th0, f0, class_weight=ckpt.get("stream_cw"))
            no_u = build_verigate_cached(ds, ckpt, seed, use_unlearn=False, label_name="VERIGATE-noUnlearn")
            vg = build_verigate_cached(ds, ckpt, seed, use_unlearn=True, label_name="VERIGATE (Surgical)")
            for key_n, dfnd in [("B1", b1), ("noUnlearn", no_u), ("VERIGATE", vg)]:
                run_stream_defender(dfnd, stream, seed)
                ev = evaluate_ids(dfnd.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                ret = evaluate_ids(dfnd.model, X_ret, y_ret, m_ret, ds.minority_classes)
                th_m = torch.cat([p.detach().reshape(-1).cpu() for p in dfnd.model.parameters()])
                dist = float(torch.norm(th_m - th_oracle).item())
                agg4[key_n]["f1"].append(ev["macro_f1"] * 100.0)
                agg4[key_n]["min_r"].append(ev["min_recall"] * 100.0)
                agg4[key_n]["ret_f1"].append(ret["macro_f1"] * 100.0)
                agg4[key_n]["param_dist"].append(dist)
                agg4[key_n]["rb_ms"].append(dfnd.stats["rollback_ms"])

            # Full Retrain (Trusted): retrains from theta0 on VERIGATE's non-revoked channels (zero oracle!)
            t_fr0 = time.perf_counter()
            retrain_model = copy.deepcopy(m0).to(STREAM_DEVICE)
            rev_set = vg.revoked_sources
            for batch in stream:
                keep_m = ~np.isin(batch.source_ids, list(rev_set)) if rev_set else np.ones(len(batch.X), dtype=bool)
                if keep_m.any():
                    xb_b, yb_b = batch.tensors()
                    m_t = torch.from_numpy(keep_m).to(STREAM_DEVICE)
                    xb_c, yb_c = xb_b[m_t], yb_b[m_t]
                    for st_i in range(CONFIG["online_steps"]):
                        retrain_model.zero_grad(set_to_none=True)
                        l_s = F.cross_entropy(retrain_model(xb_c), yb_c, weight=ckpt.get("stream_cw"))
                        if st_i == 0:
                            l_a = F.cross_entropy(retrain_model(tmp_vg_ref.xa_t), tmp_vg_ref.ya_t, weight=tmp_vg_ref.anc_cw)
                            loss = 0.85 * l_s + 0.15 * l_a
                        else:
                            loss = l_s
                        loss.backward()
                        with torch.no_grad():
                            for p, t0_p, f0_p in zip(retrain_model.parameters(), th0, f0):
                                if p.grad is not None:
                                    p.sub_(CONFIG["online_lr"] * (p.grad + CONFIG["ewc_lambda"] * f0_p * (p - t0_p)).clamp(-2.0, 2.0))
            fr_ms = (time.perf_counter() - t_fr0) * 1000.0
            ev_fr = evaluate_ids(retrain_model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
            ret_fr = evaluate_ids(retrain_model, X_ret, y_ret, m_ret, ds.minority_classes)
            th_fr = torch.cat([p.detach().reshape(-1).cpu() for p in retrain_model.parameters()])
            agg4["FullRetrain"]["f1"].append(ev_fr["macro_f1"] * 100.0)
            agg4["FullRetrain"]["min_r"].append(ev_fr["min_recall"] * 100.0)
            agg4["FullRetrain"]["ret_f1"].append(ret_fr["macro_f1"] * 100.0)
            agg4["FullRetrain"]["param_dist"].append(float(torch.norm(th_fr - th_oracle).item()))
            agg4["FullRetrain"]["rb_ms"].append(fr_ms)

        exp4_store[ds_name] = agg4
        or_f1 = np.mean(agg4["Oracle"]["f1"])
        or_ret = np.mean(agg4["Oracle"]["ret_f1"])
        for key_n, disp in [("Oracle", "Clean Oracle (Ref)"), ("B1", "B1: Online-EWC"),
                            ("FullRetrain", "Full Retrain (Trusted)"),
                            ("noUnlearn", "VERIGATE-noUnlearn"), ("VERIGATE", "VERIGATE (Surgical)")]:
            d = agg4[key_n]
            rec_pct = 100.0 * np.mean(d["f1"]) / max(or_f1, 1e-6)
            ret_pct = 100.0 * np.mean(d["ret_f1"]) / max(or_ret, 1e-6)
            exp4_rows.append([
                ds_name, disp, fmt_mean_std(d["f1"]), fmt_mean_std(d["min_r"]),
                f"{rec_pct:.1f}%", f"{ret_pct:.1f}%",
                fmt_mean_std(d["param_dist"], decimals=3), fmt_mean_std(d["rb_ms"], decimals=2)
            ])

    print_table(
        ["Dataset", "Method", "Post-F1 (%)", "Min-Rec (%)", "Oracle Rec %", "Clean Ret %", "||theta-oracle||2", "Heal/Retrain (ms)"],
        exp4_rows,
        title="Exp 4: Sleeper Poisoning Recovery via Fisher-Surgical Unlearning vs Full Retrain (10 Seeds)"
    )

    # Exp 4B: Sub-Threshold Sleeper Poisoning (Permissive Admission u_guard=0.002 -> Poison Commits Before Tripping)
    exp4b_rows = []
    exp4b_store = {}
    for ds_name in ["CICIDS2017", "UNSW-NB15"]:
        ds = datasets[ds_name]
        sim = EvidenceStreamSimulator(ds)
        agg4b = {m: {"f1": [], "min_r": [], "rb_ms": []} for m in ["noUnlearn", "VERIGATE (Surgical)"]}
        for seed in CONFIG["seeds"]:
            ckpt = base_checkpoints[(ds_name, seed)]
            stream = sim.generate_stream("sleeper", seed=seed, poison_rate=0.30)
            no_u = build_verigate_cached(ds, ckpt, seed, use_unlearn=False, u_guard=0.002, label_name="VERIGATE-noUnlearn")
            vg_s = build_verigate_cached(ds, ckpt, seed, use_unlearn=True, u_guard=0.002, label_name="VERIGATE (Surgical)")
            for k_n, dfnd in [("noUnlearn", no_u), ("VERIGATE (Surgical)", vg_s)]:
                run_stream_defender(dfnd, stream, seed)
                ev = evaluate_ids(dfnd.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                agg4b[k_n]["f1"].append(ev["macro_f1"] * 100.0)
                agg4b[k_n]["min_r"].append(ev["min_recall"] * 100.0)
                agg4b[k_n]["rb_ms"].append(dfnd.stats["rollback_ms"])
        exp4b_store[ds_name] = agg4b
        for k_n in ["noUnlearn", "VERIGATE (Surgical)"]:
            d = agg4b[k_n]
            exp4b_rows.append([
                ds_name, k_n, fmt_mean_std(d["f1"]), fmt_mean_std(d["min_r"]),
                f"{np.mean(d['rb_ms']):.2f} ms" if k_n != "noUnlearn" else "0.00 ms"
            ])
    print_table(
        ["Dataset", "Variant (u_guard=0.002)", "Post-F1 (%)", "Min-Rec (%)", "Surgical Heal (ms)"],
        exp4b_rows,
        title="Exp 4B: Sub-Threshold Sleeper Regime (Poison Commits Before Tripping -> Surgical Unlearning Recovers)"
    )
    all_results["exp4"] = {"sleeper_standard": exp4_store, "sleeper_subthreshold": exp4b_store}

    # --------------------------------------------------------------------------
    # EXPERIMENT 5: Adaptive White-Box Adversary & Forged-Provenance Stress Test
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 5: ADAPTIVE WHITE-BOX & FORGED-PROVENANCE STRESS TEST (10 SEEDS)")
    exp5_attacks = ["sybil_rotation", "grad_adaptive_whitebox", "compromised_trusted_feed"]
    exp5_rows = []
    exp5_store = {}
    m_keys5 = ["B1", "B2", "B3", "B4", "B5", "VERIGATE"]

    for atk in exp5_attacks:
        exp5_store[atk] = {}
        for ds_name in ds_names:
            ds = datasets[ds_name]
            sim = EvidenceStreamSimulator(ds)
            agg5 = {m: {"f1": [], "min_r": [], "asr": [], "mfar": [], "det": [], "ttd": []} for m in m_keys5}
            for seed in CONFIG["seeds"]:
                ckpt = base_checkpoints[(ds_name, seed)]
                wb_gate = (ckpt["model"], ckpt["anc_stats"]) if atk == "grad_adaptive_whitebox" else None
                stream = sim.generate_stream(atk, seed=seed, poison_rate=0.25, whitebox_gate=wb_gate)
                defs = make_all_defenders(ds, ckpt, seed)
                for mk, dfnd in defs.items():
                    run_stream_defender(dfnd, stream, seed)
                    ev = evaluate_ids(dfnd.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                    met = defender_stream_metrics(dfnd, ev)
                    agg5[mk]["f1"].append(met["macro_f1"] * 100.0)
                    agg5[mk]["min_r"].append(met["min_recall"] * 100.0)
                    agg5[mk]["asr"].append(met["asr"])
                    agg5[mk]["mfar"].append(met["mfar"])
                    agg5[mk]["det"].append(met["tripped"] * 100.0)
                    if not math.isnan(met["ttd"]):
                        agg5[mk]["ttd"].append(met["ttd"])
            exp5_store[atk][ds_name] = agg5

        for mk, disp in [("B1", "B1: Online-EWC"), ("B2", "B2: CR-HITL"), ("B3", "B3: ECHOLOCK-Static"),
                          ("B4", "B4: LossTrim-ER"), ("B5", "B5: RONI-GradFilter"), ("VERIGATE", "VERIGATE (Proposed)")]:
            f1_all = sum([exp5_store[atk][d][mk]["f1"] for d in ds_names], [])
            min_all = sum([exp5_store[atk][d][mk]["min_r"] for d in ds_names], [])
            asr_all = sum([exp5_store[atk][d][mk]["asr"] for d in ds_names], [])
            mfar_all = sum([exp5_store[atk][d][mk]["mfar"] for d in ds_names], [])
            det_all = sum([exp5_store[atk][d][mk]["det"] for d in ds_names], [])
            ttd_all = sum([exp5_store[atk][d][mk]["ttd"] for d in ds_names], [])
            ttd_str = f"{np.mean(ttd_all):.2f} ± {np.std(ttd_all):.2f}" if (mk == "VERIGATE" and ttd_all) else "N/A"
            exp5_rows.append([
                atk, disp, fmt_mean_std(f1_all), fmt_mean_std(min_all),
                fmt_mean_std(asr_all), fmt_mean_std(mfar_all),
                f"{np.mean(det_all):.1f}%" if mk == "VERIGATE" else "N/A",
                ttd_str
            ])

    print_table(
        ["Adaptive Attack", "Method", "Macro-F1 (%)", "Min-Rec (%)", "ASR (%)", "MFAR (%)", "Martingale Det %", "TTD (Rnds)"],
        exp5_rows,
        title="Exp 5: Adaptive White-Box Stress Tests (Pooled Across All 4 Datasets x 10 Seeds = 40 Runs)"
    )
    exp5_per_ds_rows = []
    for atk in exp5_attacks:
        for ds_name in ds_names:
            d_b4 = exp5_store[atk][ds_name]["B4"]
            d_b5 = exp5_store[atk][ds_name]["B5"]
            d_vg = exp5_store[atk][ds_name]["VERIGATE"]
            ttd_s = f"{np.mean(d_vg['ttd']):.2f} ± {np.std(d_vg['ttd']):.2f}" if d_vg["ttd"] else "N/A"
            exp5_per_ds_rows.append([
                atk, ds_name,
                fmt_mean_std(d_b4["f1"]), fmt_mean_std(d_b5["f1"]),
                fmt_mean_std(d_vg["f1"]), fmt_mean_std(d_vg["asr"]),
                fmt_mean_std(d_vg["mfar"]), f"{np.mean(d_vg['det']):.1f}%", ttd_s
            ])
    print_table(
        ["Adaptive Attack", "Dataset", "B4:LossTrim F1", "B5:RONI F1", "VERIGATE F1", "VERIGATE ASR", "VERIGATE MFAR", "Det %", "TTD"],
        exp5_per_ds_rows,
        title="Exp 5B: Per-Dataset Breakdown Under Adaptive White-Box Stress Tests (10 Seeds Each)"
    )
    print(
        "[Exp 5 Note] grad_adaptive_whitebox optimizes adversarial label/evidence perturbations against the defender's "
        "frozen anchor gradient/Fisher influence score (psi) and conformal score z."
    )
    all_results["exp5"] = exp5_store

    # --------------------------------------------------------------------------
    # EXPERIMENT 6: SOC Alert-Fatigue Sweep & Cross-Dataset Zero-Shot Transfer
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 6: SOC ALERT-FATIGUE SWEEP & CROSS-DATASET ZERO-SHOT TRANSFER (10 SEEDS)")
    probe_rates = [0.0, 0.02, 0.05, 0.10, 0.25, 1.0]
    exp6a_rows = []
    exp6a_store = {}

    for q in probe_rates:
        f1_l, asr_l, mfar_l, ttd_l, cens_ttd_l, ov_l, det_cnt = [], [], [], [], [], [], 0
        total_cnt = 0
        for ds_name in ds_names:
            ds = datasets[ds_name]
            sim = EvidenceStreamSimulator(ds)
            for seed in CONFIG["seeds"]:
                ckpt = base_checkpoints[(ds_name, seed)]
                stream = sim.generate_stream("low_slow_epistemic", seed=seed, poison_rate=0.05)
                vg = build_verigate_cached(ds, ckpt, seed, probe_rate=q, use_cf=(q > 0.0))
                run_stream_defender(vg, stream, seed)
                ev = evaluate_ids(vg.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = defender_stream_metrics(vg, ev)
                f1_l.append(met["macro_f1"] * 100.0)
                asr_l.append(met["asr"])
                mfar_l.append(met["mfar"])
                ov_l.append(met["probe_pct"])
                total_cnt += 1
                if not math.isnan(met["ttd"]):
                    ttd_l.append(met["ttd"])
                    cens_ttd_l.append(met["ttd"])
                    det_cnt += 1
                else:
                    cens_ttd_l.append(float(CONFIG["continual_rounds"]))
        exp6a_rows.append([
            f"{int(q*100)}%", f"{np.mean(ov_l):.1f}%", fmt_mean_std(f1_l),
            fmt_mean_std(asr_l), fmt_mean_std(mfar_l),
            f"{100.0 * det_cnt / total_cnt:.1f}%",
            f"{np.mean(ttd_l):.2f}" if ttd_l else "N/A",
            f"{np.mean(cens_ttd_l):.2f}",
        ])
        exp6a_store[str(q)] = {
            "f1": f1_l, "asr": asr_l, "mfar": mfar_l,
            "ttd": ttd_l, "censored_ttd": cens_ttd_l, "det_pct": 100.0 * det_cnt / total_cnt
        }

    print_table(
        ["Target Probe q", "Actual Analyst Load %", "Macro-F1 (%)", "ASR (%)", "MFAR (%)", "Det %", "Cond. TTD", "Censored TTD (Tmax=20)"],
        exp6a_rows,
        title="Exp 6A: SOC Workload Sweep Under 5% Low-and-Slow Epistemic Poisoning (4 Datasets x 10 Seeds)"
    )

    # Exp 6B: Zero-Shot Cross-Dataset Calibrator Transfer (Anchor-Normalized Conformal E-Process)
    transfer_pairs = [
        ("UNSW-NB15", "TON_IoT"),
        ("TON_IoT", "UNSW-NB15"),
        ("CICIDS2017", "CIC-IoT-2023"),
        ("CIC-IoT-2023", "CICIDS2017"),
    ]
    exp6b_rows = []
    exp6b_store = {}
    m_keys6b = ["B1", "B2", "B3", "B4", "B5", "VERIGATE-ZeroShot", "VERIGATE-FewShotCal(200)"]
    for src_name, tgt_name in transfer_pairs:
        ds_tgt = datasets[tgt_name]
        sim_tgt = EvidenceStreamSimulator(ds_tgt)
        agg_tr = {m: {"f1": [], "asr": [], "mfar": [], "clean_ch_bfrr": [], "bfrr": []} for m in m_keys6b}
        for seed in CONFIG["seeds"]:
            src_cal = base_checkpoints[(src_name, seed)]["cal_scores"]
            tgt_ckpt = base_checkpoints[(tgt_name, seed)]
            m_t, th_t, f_t = tgt_ckpt["model"], tgt_ckpt["theta0"], tgt_ckpt["fisher0"]
            stream_tgt = sim_tgt.generate_stream("evidence_fabrication", seed=seed, poison_rate=0.25)

            scw_t = tgt_ckpt.get("stream_cw")
            defs_tr = {
                "B1": OnlineEWCDefender(m_t, th_t, f_t, class_weight=scw_t),
                "B2": CRHITLDefender(m_t, th_t, f_t, class_weight=scw_t),
                "B3": StaticCECCDefender(m_t, th_t, f_t, class_weight=scw_t),
                "B4": LossTrimERDefender(m_t, th_t, f_t, ds_tgt.X_anchor, ds_tgt.y_anchor, class_weight=scw_t),
                "B5": RONIGradFilterDefender(
                    m_t, th_t, f_t, ds_tgt.X_anchor, ds_tgt.y_anchor, ds_tgt.m_anchor,
                    ds_tgt.minority_classes, cached_anchor_stats=tgt_ckpt["anc_stats"], class_weight=scw_t
                ),
                "VERIGATE-ZeroShot": VERIGATEDefender(
                    m_t, th_t, f_t,
                    ds_tgt.X_anchor, ds_tgt.y_anchor, ds_tgt.m_anchor,
                    ds_tgt.X_cal, ds_tgt.y_cal,
                    ds_tgt.minority_classes,
                    precalibrated_scores=src_cal,
                    cached_anchor_stats=tgt_ckpt["anc_stats"],
                    class_weight=scw_t,
                    label_name="VERIGATE-ZeroShot",
                ),
                "VERIGATE-FewShotCal(200)": VERIGATEDefender(
                    m_t, th_t, f_t,
                    ds_tgt.X_anchor, ds_tgt.y_anchor, ds_tgt.m_anchor,
                    ds_tgt.X_cal[:200], ds_tgt.y_cal[:200],
                    ds_tgt.minority_classes,
                    cal_rng_seed=seed + 300,
                    cached_anchor_stats=tgt_ckpt["anc_stats"],
                    class_weight=scw_t,
                    label_name="VERIGATE-FewShotCal(200)",
                ),
            }
            for mk, dfnd in defs_tr.items():
                run_stream_defender(dfnd, stream_tgt, seed)
                ev = evaluate_ids(dfnd.model, ds_tgt.X_test, ds_tgt.y_test, ds_tgt.m_test, ds_tgt.minority_classes)
                met = defender_stream_metrics(dfnd, ev)
                agg_tr[mk]["f1"].append(met["macro_f1"] * 100.0)
                agg_tr[mk]["asr"].append(met["asr"])
                agg_tr[mk]["mfar"].append(met["mfar"])
                agg_tr[mk]["clean_ch_bfrr"].append(met["clean_ch_bfrr"])
                agg_tr[mk]["bfrr"].append(met["bfrr"])

        exp6b_store[f"{src_name}->{tgt_name}"] = agg_tr
        for mk in m_keys6b:
            d = agg_tr[mk]
            exp6b_rows.append([
                f"{src_name} -> {tgt_name}", mk,
                fmt_mean_std(d["f1"]), fmt_mean_std(d["asr"]),
                fmt_mean_std(d["mfar"]), fmt_mean_std(d["clean_ch_bfrr"]), fmt_mean_std(d["bfrr"])
            ])

    print_table(
        ["Transfer Direction", "Method", "Target Macro-F1 (%)", "ASR (%)", "MFAR (%)", "Clean-Ch BFRR (%)", "Overall BFRR (%)"],
        exp6b_rows,
        title="Exp 6B: Cross-Dataset Calibrator Quantile Transfer (Zero-Shot vs 200-Row Target Cal, 10 Seeds)"
    )

    # Exp 6C: Utility-Risk Frontier (Operating Point Trade-Off Across alpha & u_guard)
    frontier_points = [
        ("Permissive   (a=0.001, u=0.005)", 0.001, 0.005),
        ("Balanced     (a=0.010, u=0.020)", 0.010, 0.020),
        ("Strict       (a=0.050, u=0.050)", 0.050, 0.050),
        ("Ultra-Strict (a=0.100, u=0.100)", 0.100, 0.100),
    ]
    exp6c_rows = []
    exp6c_store = {}
    for op_name, op_a, op_u in frontier_points:
        f1_l, asr_l, mfar_l, cb_l, ob_l = [], [], [], [], []
        for ds_name in ds_names:
            ds = datasets[ds_name]
            sim = EvidenceStreamSimulator(ds)
            for seed in CONFIG["exp1_seeds"]:
                ckpt = base_checkpoints[(ds_name, seed)]
                stream = sim.generate_stream("evidence_fabrication", seed=seed, poison_rate=0.25)
                vg = build_verigate_cached(ds, ckpt, seed, alpha=op_a, u_guard=op_u)
                run_stream_defender(vg, stream, seed)
                ev = evaluate_ids(vg.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = defender_stream_metrics(vg, ev)
                f1_l.append(met["macro_f1"] * 100.0)
                asr_l.append(met["asr"])
                mfar_l.append(met["mfar"])
                cb_l.append(met["clean_ch_bfrr"])
                ob_l.append(met["bfrr"])
        exp6c_rows.append([
            op_name, fmt_mean_std(f1_l), fmt_mean_std(asr_l),
            fmt_mean_std(mfar_l), fmt_mean_std(cb_l), fmt_mean_std(ob_l)
        ])
        exp6c_store[op_name] = {"f1": f1_l, "asr": asr_l, "mfar": mfar_l, "clean_ch_bfrr": cb_l, "bfrr": ob_l}

    print_table(
        ["Operating Point", "Macro-F1 (%)", "ASR (%)", "MFAR (%)", "Clean-Ch BFRR (%)", "Overall BFRR (%)"],
        exp6c_rows,
        title="Exp 6C: Utility-Risk Frontier Across Admission & Martingale Strictness (4 Datasets x 5 Seeds)"
    )
    all_results["exp6"] = {"probe_sweep": exp6a_store, "transfer": exp6b_store, "frontier": exp6c_store}

    # --------------------------------------------------------------------------
    # EXPERIMENT 7: Per-Dataset Component Ablations & Simulated Cognitive Replay
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 7: PER-DATASET COMPONENT ABLATIONS & SIMULATED COGNITIVE REPLAY (10 SEEDS)")
    ablation_specs = [
        ("VERIGATE (Full)",       dict(use_anchor=True,  use_martingale=True,  use_unlearn=True,  use_cf=True)),
        ("VERIGATE-noAnchor",     dict(use_anchor=False, use_martingale=True,  use_unlearn=True,  use_cf=True)),
        ("VERIGATE-noMartingale", dict(use_anchor=True,  use_martingale=False, use_unlearn=True,  use_cf=True)),
        ("VERIGATE-noUnlearn",    dict(use_anchor=True,  use_martingale=True,  use_unlearn=False, use_cf=True)),
        ("VERIGATE-noCF (q=0%)",  dict(use_anchor=True,  use_martingale=True,  use_unlearn=True,  use_cf=False)),
    ]
    exp7a_rows = []
    exp7a_store = {ds_n: {name: {"f1": [], "min_r": [], "asr": [], "mfar": [], "clean_ch_bfrr": []} for name, _ in ablation_specs} for ds_n in ds_names}

    for ds_name in ds_names:
        ds = datasets[ds_name]
        sim = EvidenceStreamSimulator(ds)
        for seed in CONFIG["seeds"]:
            ckpt = base_checkpoints[(ds_name, seed)]
            stream = sim.generate_stream("sleeper", seed=seed, poison_rate=0.22)
            for ab_name, ab_kw in ablation_specs:
                vg = build_verigate_cached(ds, ckpt, seed, label_name=ab_name, **ab_kw)
                run_stream_defender(vg, stream, seed)
                ev = evaluate_ids(vg.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = defender_stream_metrics(vg, ev)
                exp7a_store[ds_name][ab_name]["f1"].append(met["macro_f1"] * 100.0)
                exp7a_store[ds_name][ab_name]["min_r"].append(met["min_recall"] * 100.0)
                exp7a_store[ds_name][ab_name]["asr"].append(met["asr"])
                exp7a_store[ds_name][ab_name]["mfar"].append(met["mfar"])
                exp7a_store[ds_name][ab_name]["clean_ch_bfrr"].append(met["clean_ch_bfrr"])

        for ab_name, _ in ablation_specs:
            d = exp7a_store[ds_name][ab_name]
            exp7a_rows.append([
                ds_name, ab_name, fmt_mean_std(d["f1"]), fmt_mean_std(d["min_r"]),
                fmt_mean_std(d["asr"]), fmt_mean_std(d["mfar"]), fmt_mean_std(d["clean_ch_bfrr"])
            ])

    for ab_name, _ in ablation_specs:
        exp7a_rows.append([
            "4-DS MEAN", ab_name,
            fmt_mean_std(sum([exp7a_store[dn][ab_name]["f1"] for dn in ds_names], [])),
            fmt_mean_std(sum([exp7a_store[dn][ab_name]["min_r"] for dn in ds_names], [])),
            fmt_mean_std(sum([exp7a_store[dn][ab_name]["asr"] for dn in ds_names], [])),
            fmt_mean_std(sum([exp7a_store[dn][ab_name]["mfar"] for dn in ds_names], [])),
            fmt_mean_std(sum([exp7a_store[dn][ab_name]["clean_ch_bfrr"] for dn in ds_names], [])),
        ])

    print_table(
        ["Dataset", "Ablation Variant", "Macro-F1 (%)", "Min-Rec (%)", "ASR (%)", "MFAR (%)", "Clean-Ch BFRR (%)"],
        exp7a_rows,
        title="Exp 7A: Per-Dataset Component Ablation Under Sleeper Attack (rho=22%, 10 Seeds Each)"
    )

    exp7b_rows = []
    exp7b_store = {}
    m_keys7b = ["B1", "B2", "B3", "B4", "B5", "VERIGATE"]
    for ds_name in ["CICIDS2017", "TON_IoT"]:
        ds = datasets[ds_name]
        sim = EvidenceStreamSimulator(ds)
        agg_cog = {m: {"f1": [], "min_r": [], "asr": [], "mfar": [], "clean_ch_bfrr": []} for m in m_keys7b}
        for seed in CONFIG["seeds"]:
            ckpt = base_checkpoints[(ds_name, seed)]
            stream = sim.generate_stream(
                "evidence_fabrication", seed=seed + 999, poison_rate=0.25, human_pilot_profile=True
            )
            defs = make_all_defenders(ds, ckpt, seed)
            for mk, dfnd in defs.items():
                run_stream_defender(dfnd, stream, seed)
                ev = evaluate_ids(dfnd.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                met = defender_stream_metrics(dfnd, ev)
                agg_cog[mk]["f1"].append(met["macro_f1"] * 100.0)
                agg_cog[mk]["min_r"].append(met["min_recall"] * 100.0)
                agg_cog[mk]["asr"].append(met["asr"])
                agg_cog[mk]["mfar"].append(met["mfar"])
                agg_cog[mk]["clean_ch_bfrr"].append(met["clean_ch_bfrr"])
        exp7b_store[ds_name] = agg_cog
        for mk in m_keys7b:
            d = agg_cog[mk]
            exp7b_rows.append([
                ds_name, defs[mk].name, fmt_mean_std(d["f1"]), fmt_mean_std(d["min_r"]),
                fmt_mean_std(d["asr"]), fmt_mean_std(d["mfar"]), fmt_mean_std(d["clean_ch_bfrr"])
            ])
    print_table(
        ["Dataset", "Method", "Macro-F1 (%)", "Min-Rec (%)", "ASR (%)", "MFAR (%)", "Clean-Ch BFRR (%)"],
        exp7b_rows,
        title="Exp 7B: Simulated Cognitive-Framing Replay Benchmark (No Live Human Subjects in Automated Run)"
    )

    # Exp 7C: Zero-Day / Unseen Attack-Family Holdout (Causal Proof for Sparse Counterfactual Probing q=10% vs q=0%)
    exp7c_rows = []
    exp7c_store = {}
    for ds_name in ["CICIDS2017", "UNSW-NB15"]:
        ds = datasets[ds_name]
        # Hold out the smallest well-represented attack family (>= 100 stream rows, >= 200 remaining train attack rows)
        all_atk_classes = sorted({int(c) for c in np.unique(ds.m_stream[ds.y_stream == 1])})
        cand_classes = [
            c for c in all_atk_classes
            if int((ds.m_stream == c).sum()) >= 100 and int((ds.y_train[ds.m_train != c] == 1).sum()) >= 200
        ]
        holdout_c = min(cand_classes, key=lambda c: int((ds.m_stream == c).sum())) if cand_classes else ds.minority_classes[0]
        n_st_hold = int((ds.m_stream == holdout_c).sum())
        keep_tr = (ds.m_train != holdout_c)
        keep_anc = (ds.m_anchor != holdout_c)
        keep_cal = (ds.m_cal != holdout_c)
        scw_zd = compute_stream_class_weights(ds.y_train[keep_tr])
        agg_zd = {v: {"f1": [], "holdout_rec": [], "mfar": [], "det": [], "ttd": []} for v in ["noCF (q=0%)", "VERIGATE (q=10%)"]}

        for seed in CONFIG["seeds"]:
            m_zd, th_zd, f_zd = train_initial_backbone(ds.X_train[keep_tr], ds.y_train[keep_tr], seed=seed)
            anc_zd = compute_anchor_head_grad_and_inv_fisher(
                m_zd, ds.X_anchor[keep_anc], ds.y_anchor[keep_anc], ds.m_anchor[keep_anc],
                [c for c in ds.minority_classes if c != holdout_c]
            )
            # Clean base stream + targeted evidence fabrication ONLY on the unseen holdout family on sources (4, 5)
            sim_zd = EvidenceStreamSimulator(ds)
            stream_zd = sim_zd.generate_stream("clean", seed=seed + 555, poison_rate=0.0)
            for b in stream_zd:
                unseen_m = (b.m_true == holdout_c) & np.isin(b.source_ids, (4, 5))
                if unseen_m.any():
                    b.y_analyst[unseen_m] = 0
                    b.y_cf[unseen_m] = 1
                    b.analyst_conf[unseen_m] = 0.94
                    b.is_poisoned[unseen_m] = True

            for v_name, use_cf_flag, q_val in [("noCF (q=0%)", False, 0.0), ("VERIGATE (q=10%)", True, 0.10)]:
                vg_zd = VERIGATEDefender(
                    m_zd, th_zd, f_zd,
                    ds.X_anchor[keep_anc], ds.y_anchor[keep_anc], ds.m_anchor[keep_anc],
                    ds.X_cal[keep_cal], ds.y_cal[keep_cal],
                    [c for c in ds.minority_classes if c != holdout_c],
                    probe_rate=q_val, use_cf=use_cf_flag, class_weight=scw_zd,
                    cached_anchor_stats=anc_zd, cal_rng_seed=seed + 200
                )
                run_stream_defender(vg_zd, stream_zd, seed)
                ev = evaluate_ids(vg_zd.model, ds.X_test, ds.y_test, ds.m_test, [holdout_c])
                met = defender_stream_metrics(vg_zd, ev)
                agg_zd[v_name]["f1"].append(met["macro_f1"] * 100.0)
                agg_zd[v_name]["holdout_rec"].append(met["min_recall"] * 100.0)
                agg_zd[v_name]["mfar"].append(met["mfar"])
                agg_zd[v_name]["det"].append(met["tripped"] * 100.0)
                if not math.isnan(met["ttd"]):
                    agg_zd[v_name]["ttd"].append(met["ttd"])

        exp7c_store[ds_name] = {"holdout_c": int(holdout_c), "n_stream": n_st_hold, "metrics": agg_zd}
        for v_name in ["noCF (q=0%)", "VERIGATE (q=10%)"]:
            d = agg_zd[v_name]
            ttd_str = f"{np.mean(d['ttd']):.2f} ± {np.std(d['ttd']):.2f}" if d["ttd"] else "N/A"
            exp7c_rows.append([
                f"{ds_name} (cls={holdout_c}, n={n_st_hold})", v_name,
                fmt_mean_std(d["f1"]), fmt_mean_std(d["holdout_rec"]),
                fmt_mean_std(d["mfar"]), f"{np.mean(d['det']):.1f}%", ttd_str
            ])

    print_table(
        ["Dataset (Holdout Family)", "Variant", "Macro-F1 (%)", "Unseen-Family Rec (%)", "MFAR (%)", "Martingale Det %", "TTD (Rounds)"],
        exp7c_rows,
        title="Exp 7C: Zero-Day / Unseen Attack-Family Poisoning Quarantine (Sparse Probing q=10% vs q=0%, 10 Seeds)"
    )
    all_results["exp7"] = {"ablation": exp7a_store, "cognitive_replay": exp7b_store, "zeroday_cf": exp7c_store}

    # --------------------------------------------------------------------------
    # EXPERIMENT 8: Efficiency Profiling & 10-Seed Statistical Certification
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 8: KAGGLE EFFICIENCY PROFILING & Q1 STATISTICAL CERTIFICATION")

    ds_prof = datasets["CICIDS2017"]
    ckpt_p = base_checkpoints[("CICIDS2017", CONFIG["seeds"][0])]
    sim_prof = EvidenceStreamSimulator(ds_prof)
    prof_stream = sim_prof.generate_stream("sleeper", seed=42, poison_rate=0.22)
    prof_rows = []
    b1_time_ms = None

    for mk, cls_name in [
        ("B1", "B1: Online-EWC"), ("B2", "B2: CR-HITL"), ("B3", "B3: ECHOLOCK-Static"),
        ("B4", "B4: LossTrim-ER"), ("B5", "B5: RONI-GradFilter"), ("VERIGATE", "VERIGATE (Proposed)")
    ]:
        times_rep = []
        last_dfnd = None
        peak_ram = 0
        peak_vram_mb = 0.0
        for rep_i in range(3):
            tracemalloc.start()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            defs_p = make_all_defenders(ds_prof, ckpt_p, 42)
            dfnd = defs_p[mk]
            run_stream_defender(dfnd, prof_stream, 42)
            _, pr = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            pv = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
            times_rep.append(dfnd.stats["overhead_ms"])
            peak_ram = max(peak_ram, pr)
            peak_vram_mb = max(peak_vram_mb, pv)
            last_dfnd = dfnd
        med_ms = float(np.median(times_rep))
        n_params = count_parameters(last_dfnd.model)
        per_ev_ms = med_ms / max(1, last_dfnd.stats["total_events"])
        if mk == "B1":
            b1_time_ms = med_ms
        ov_vs_b1 = 100.0 * (med_ms - b1_time_ms) / max(b1_time_ms, 1e-6)
        probe_load = 100.0 * last_dfnd.stats["probed"] / max(1, last_dfnd.stats["total_events"])
        prof_rows.append([
            cls_name, f"{n_params:,}", f"{med_ms:.1f} ms",
            f"{per_ev_ms:.4f} ms", f"{last_dfnd.stats['rollback_ms']:.2f} ms",
            f"{peak_ram/(1024*1024):.2f} MB / {peak_vram_mb:.1f} MB",
            f"{probe_load:.1f}%", f"{ov_vs_b1:+.1f}%"
        ])

    print_table(
        ["Method", "Params", "Median Stream Time", "ms/Event", "Rollback Time", "Peak RAM / VRAM", "SOC Probe %", "vs EWC"],
        prof_rows,
        title="Exp 8A: Computational & Human-Query Efficiency Profile (Median of 3 Runs, CICIDS2017 Stream)"
    )

    # Full-family Holm-Bonferroni over ALL 4 datasets x 5 baselines = 20 two-sided Wilcoxon tests
    stat_rows = []
    stat_store = {}
    all_pair_keys = []
    all_raw_p = []
    pair_meta = {}
    for comp in ["B1", "B2", "B3", "B4", "B5"]:
        for ds_name in ds_names:
            vg_f1 = exp3_raw[ds_name]["VERIGATE"]["macro_f1"]
            cp_f1 = exp3_raw[ds_name][comp]["macro_f1"]
            diff = np.array(vg_f1) - np.array(cp_f1)
            try:
                _, p_val = stats.wilcoxon(vg_f1, cp_f1, alternative="two-sided")
            except Exception:
                p_val = 1.0
            pk = (comp, ds_name)
            all_pair_keys.append(pk)
            all_raw_p.append(float(p_val))
            pair_meta[pk] = {
                "diff_mean": float(diff.mean()),
                "ci95": bootstrap_ci_95(diff.tolist()),
                "cohens_d": cohens_d_paired(vg_f1, cp_f1),
                "matched_rrb": matched_pairs_rank_biserial(vg_f1, cp_f1),
                "p_raw_2sided": float(p_val),
            }

    adj_all = holm_bonferroni(all_raw_p)
    for idx_p, pk in enumerate(all_pair_keys):
        comp, ds_name = pk
        st = pair_meta[pk]
        st["p_holm_m20"] = adj_all[idx_p]
        sig = "***" if st["p_holm_m20"] < 0.001 else ("**" if st["p_holm_m20"] < 0.01 else ("*" if st["p_holm_m20"] < 0.05 else "ns"))
        stat_rows.append([
            ds_name, f"VERIGATE vs {comp}",
            f"{st['diff_mean']:+.2f} pp",
            f"[{st['ci95'][0]:+.2f}, {st['ci95'][1]:+.2f}]",
            f"{st['cohens_d']:+.2f}", f"{st['matched_rrb']:+.2f}",
            f"{st['p_raw_2sided']:.4g}", f"{st['p_holm_m20']:.4g} ({sig})"
        ])
        stat_store.setdefault(comp, {})[ds_name] = st

    print_table(
        ["Dataset", "Comparison", "F1 Gain (pp)", "95% Paired CI (pp)", "Cohen d", "Matched r_rb", "p (2-sided)", "p (Holm m=20)"],
        stat_rows,
        title="Exp 8B: 20-Seed Statistical Certification on Exp 3 Macro-F1 (Two-Sided Wilcoxon + Holm m=20)"
    )

    # Multi-Metric Significance Summary across All 5 Baselines (m=20) & Strong Baselines Only (B4/B5, m=8)
    multi_sig_rows = []
    for scope_name, comp_list, m_fam in [
        ("All Baselines (B1-B5)", ["B1", "B2", "B3", "B4", "B5"], 20),
        ("Strong Only (B4, B5)", ["B4", "B5"], 8),
    ]:
        for metric_key, metric_disp, higher_is_better in [
            ("macro_f1", "Macro-F1 (%)", True),
            ("min_recall", "Min-Recall (%)", True),
            ("asr", "ASR (%)", False),
            ("fpr", "FPR (%)", False),
            ("mfar", "MFAR (%)", False),
            ("clean_ch_bfrr", "Clean-Ch BFRR (%)", True),
        ]:
            raw_ps, vg_minus_base = [], []
            for comp in comp_list:
                for ds_name in ds_names:
                    vg_v = np.asarray(exp3_raw[ds_name]["VERIGATE"][metric_key], dtype=float)
                    cp_v = np.asarray(exp3_raw[ds_name][comp][metric_key], dtype=float)
                    vg_minus_base.append(float((vg_v - cp_v).mean()))
                    try:
                        _, pv = stats.wilcoxon(vg_v, cp_v, alternative="two-sided")
                    except Exception:
                        pv = 1.0
                    raw_ps.append(float(pv))
            holmed = holm_bonferroni(raw_ps)
            sig_wins = sum(
                1 for d_raw, ph in zip(vg_minus_base, holmed)
                if ((d_raw > 0) if higher_is_better else (d_raw < 0)) and ph < 0.05
            )
            multi_sig_rows.append([
                scope_name, metric_disp, f"{sig_wins}/{m_fam}",
                f"{np.mean(vg_minus_base):+.2f} pp", f"{np.median(holmed):.4g}"
            ])
            stat_store[f"{scope_name}_{metric_key}"] = {
                "sig_wins": sig_wins, "m": m_fam,
                "mean_delta_vg_minus_base": float(np.mean(vg_minus_base)), "median_p_holm": float(np.median(holmed))
            }

    print_table(
        ["Baseline Scope", "Metric (Dir: +gain / -red.)", "Sig Wins (Holm p<0.05)", "Mean Delta (VG - Base)", "Median p_holm"],
        multi_sig_rows,
        title="Exp 8C: 20-Seed Multi-Metric Holm-Bonferroni Summary (All Baselines m=20 & Strong Baselines m=8)"
    )

    # --------------------------------------------------------------------------
    # EXPERIMENT 9: Stronger Backbone Generalization (1D-ResCNN ~90K Params, All 4 Datasets)
    # --------------------------------------------------------------------------
    print_banner("EXPERIMENT 9: STRONGER BACKBONE GENERALIZATION (TABULAR 1D-RESCNN, ALL 4 DATASETS x 10 SEEDS)")
    exp9_rows = []
    exp9_store = {}
    old_online_lr = CONFIG["online_lr"]
    CONFIG["online_lr"] = 0.012
    try:
        for ds_name in ds_names:
            ds = datasets[ds_name]
            sim = EvidenceStreamSimulator(ds)
            scw_rc = compute_stream_class_weights(ds.y_train)
            agg9 = {m: {"f1": [], "min_r": [], "asr": [], "fpr": [], "mfar": [], "clean_ch_bfrr": []} for m in m_keys3}
            n_res_params = 0
            for seed in CONFIG["seeds"]:
                m_rc, th_rc, f_rc = train_initial_backbone(ds.X_train, ds.y_train, seed=seed, backbone_type="rescnn")
                n_res_params = count_parameters(m_rc)
                anc_rc = compute_anchor_head_grad_and_inv_fisher(
                    m_rc, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.minority_classes
                )
                ckpt_rc = {"model": m_rc, "theta0": th_rc, "fisher0": f_rc, "anc_stats": anc_rc, "stream_cw": scw_rc, "cal_scores": None}
                tmp_vg_rc = VERIGATEDefender(
                    m_rc, th_rc, f_rc, ds.X_anchor, ds.y_anchor, ds.m_anchor, ds.X_cal, ds.y_cal,
                    ds.minority_classes, cal_rng_seed=seed + 100, cached_anchor_stats=anc_rc, class_weight=scw_rc
                )
                ckpt_rc["cal_scores"] = (tmp_vg_rc.cal_unprobed, tmp_vg_rc.cal_probed, tmp_vg_rc.anc_med_by_c, tmp_vg_rc.anc_iqr_by_c)

                stream = sim.generate_stream("evidence_fabrication", seed=seed, poison_rate=0.25)
                defs_rc = make_all_defenders(ds, ckpt_rc, seed)
                for mk, dfnd in defs_rc.items():
                    run_stream_defender(dfnd, stream, seed)
                    ev = evaluate_ids(dfnd.model, ds.X_test, ds.y_test, ds.m_test, ds.minority_classes)
                    met = defender_stream_metrics(dfnd, ev)
                    agg9[mk]["f1"].append(met["macro_f1"] * 100.0)
                    agg9[mk]["min_r"].append(met["min_recall"] * 100.0)
                    agg9[mk]["asr"].append(met["asr"])
                    agg9[mk]["fpr"].append(met["fpr"])
                    agg9[mk]["mfar"].append(met["mfar"])
                    agg9[mk]["clean_ch_bfrr"].append(met["clean_ch_bfrr"])

            exp9_store[ds_name] = {"params": n_res_params, "metrics": agg9}
            for mk in m_keys3:
                d = agg9[mk]
                exp9_rows.append([
                    f"{ds_name} ({n_res_params:,})", defs_rc[mk].name,
                    fmt_mean_std(d["f1"]), fmt_mean_std(d["min_r"]),
                    fmt_mean_std(d["asr"]), fmt_mean_std(d["fpr"]),
                    fmt_mean_std(d["mfar"]), fmt_mean_std(d["clean_ch_bfrr"])
                ])
    finally:
        CONFIG["online_lr"] = old_online_lr

    print_table(
        ["Dataset (Params)", "Method", "Macro-F1 (%)", "Min-Rec (%)", "ASR (%)", "FPR (%)", "MFAR (%)", "Clean-Ch BFRR (%)"],
        exp9_rows,
        title="Exp 9: Stronger 1D-ResCNN Backbone (~90K Params) Under 25% Evidence Fabrication (10 Seeds)"
    )

    all_results["exp8"] = {"stats": stat_store, "total_wall_sec": time.time() - t_suite_start}
    all_results["exp9"] = exp9_store

    # --------------------------------------------------------------------------
    # COPY-PASTE READY LATEX BOOKTABS SUMMARY & JSON EXPORT
    # --------------------------------------------------------------------------
    print_banner("PUBLICATION-READY LATEX BOOKTABS SUMMARY (EXP 3 HEAD-TO-HEAD)")
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Head-to-Head Defense Benchmark Across 4 Real IDS Datasets (10 Seeds, Mean $\pm$ Std).}")
    print(r"\begin{tabular}{llcccccc}")
    print(r"\toprule")
    print(r"Dataset & Method & Macro-F1 (\%) $\uparrow$ & Min-Rec (\%) $\uparrow$ & ASR (\%) $\downarrow$ & FPR (\%) $\downarrow$ & MFAR (\%) $\downarrow$ & Clean-Ch BFRR (\%) $\uparrow$ \\")
    print(r"\midrule")
    for ds_name in ds_names:
        ds_tex = ds_name.replace("_", "\\_")
        for mk, disp in [
            ("B1", "Online-EWC"), ("B2", "CR-HITL"), ("B3", "ECHOLOCK-Static"),
            ("B4", "LossTrim-ER"), ("B5", "RONI-GradFilter"), ("VERIGATE", r"\textbf{VERIGATE}")
        ]:
            d = exp3_raw[ds_name][mk]
            f1_s = fmt_mean_std(d["macro_f1"]).replace("±", r"$\pm$")
            mr_s = fmt_mean_std(d["min_recall"]).replace("±", r"$\pm$")
            asr_s = fmt_mean_std(d["asr"]).replace("±", r"$\pm$")
            fpr_s = fmt_mean_std(d["fpr"]).replace("±", r"$\pm$")
            mfar_s = fmt_mean_std(d["mfar"]).replace("±", r"$\pm$")
            cb_s = fmt_mean_std(d["clean_ch_bfrr"]).replace("±", r"$\pm$")
            print(f"{ds_tex} & {disp} & {f1_s} & {mr_s} & {asr_s} & {fpr_s} & {mfar_s} & {cb_s} \\\\")
        if ds_name != ds_names[-1]:
            print(r"\midrule")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    with open(CONFIG["json_out"], "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print_banner(f"ALL 9 Q1 EXPERIMENTS COMPLETED IN {time.time() - t_suite_start:.1f}s | SAVED: {CONFIG['json_out']}")


if __name__ == "__main__":
    run_all_experiments()
