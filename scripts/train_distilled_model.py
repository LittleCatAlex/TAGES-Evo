"""全臺地球物理測井監督預訓練與特徵蒸餾至 3D 空間推論 (Zero-Leakage 5-Fold Petrophysics Distillation)。

修正重點 (Zero-Leakage 5-Fold CV)：
1. 先依 station_id 切分 5-Fold GroupKFold，再於每一折內部嚴格僅以訓練折 df_tr 進行：
   - SequenceFeatureExtractor.fit(df_tr)（含 2D KD-Tree 與標準化尺度）
   - 電測中位數填補統計與 petro_scaler.fit（僅用 df_tr 中具真實電測之井）
   - 瓦爾特經驗轉移矩陣 empirical_trans_fold
   - 17 維 PetrophysicsTeacher 預訓練（僅用 df_tr 中之電測井，嚴禁觸碰任何驗證井）
2. 於同一折驗證井（同時統計「384 口電測井折外子集」與「全島 30,390 井全量驗證集」）評估：
   - 未蒸餾 14 維基線 Student（No-KD Baseline）
   - 17 維實測電測 Teacher（17-D Teacher，僅於驗證電測井具完整特徵；全島驗證集則為填補對照）
   - 蒸餾後 14 維 Student（Distilled Student + Pseudo-Petro + CRF）
3. 完整執行全部 5 折並彙整 5-Fold Mean ± Std 與逐折明細輸出至 reports/distillation_benchmark_metrics.json。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

from tages.features.sequence_features import SequenceFeatureExtractor, compute_column_sequence_features
from tages.models.distillation import PetrophysicsTeacher, DistilledStudentNet, DistillationLoss

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

VALID_CLASSES = [2, 3, 4, 5, 6, 7]
CLASS_MAP = {c: i for i, c in enumerate(VALID_CLASSES)}
INV_CLASS_MAP = {i: c for i, c in enumerate(VALID_CLASSES)}
L2_TO_L1 = {2: 2, 3: 2, 4: 3, 5: 3, 6: 5, 7: 4, 8: 6, 9: 6, 10: 7, 1: 1, 0: 0}


class DistillationSequenceDataset(Dataset):
    """向量化井身垂直時序資料集（支援零洩漏折內近場 K-NN 先驗與長度分桶）。"""

    def __init__(
        self,
        df: pd.DataFrame,
        extractor: SequenceFeatureExtractor,
        petro_scaler: StandardScaler,
        stride: int = 2,
        max_seq_len: int = 250,
    ):
        self.extractor = extractor
        self.petro_scaler = petro_scaler
        self.stride = stride
        self.max_seq_len = max_seq_len
        self.wells: list[dict] = []

        if len(df) == 0:
            return

        df_v = df.sort_values(by=["station_id", "depth_m"], kind="mergesort").drop_duplicates(
            subset=["station_id", "depth_m"]
        ).reset_index(drop=True)

        has_pre_enriched = "_seq_enriched_v2" in df_v.columns and all(
            c in df_v.columns for c in self.extractor.feature_names
        )
        all_feats_std = (
            self.extractor.scaler.transform(df_v[self.extractor.feature_names].values).astype(np.float32)
            if has_pre_enriched
            else None
        )

        all_depths = df_v["depth_m"].values.astype(np.float32)
        all_x97 = df_v["x_twd97"].values.astype(np.float32)
        all_y97 = df_v["y_twd97"].values.astype(np.float32)
        all_l2 = np.array([CLASS_MAP[c] for c in df_v["lithology_id"].values], dtype=np.int64)
        l1_col = "lithology_l1_id" if "lithology_l1_id" in df_v.columns else "lithology_id"
        all_l1 = df_v[l1_col].values.astype(np.int64)
        all_has_petro = df_v["has_petro"].values.astype(bool)
        all_norm_petro = self.petro_scaler.transform(
            df_v[["i_gr_filled", "log_n64_filled", "v_shale_filled"]].values.astype(np.float32)
        ).astype(np.float32)

        grouped_indices = df_v.groupby("station_id", sort=False).indices
        for st_id, idx_arr in grouped_indices.items():
            if self.stride > 1:
                idx_arr = idx_arr[:: self.stride]
            if len(idx_arr) < 2:
                continue
            if len(idx_arr) > self.max_seq_len:
                idx_arr = idx_arr[: self.max_seq_len]

            depths = all_depths[idx_arr]
            x97 = float(all_x97[idx_arr[0]])
            y97 = float(all_y97[idx_arr[0]])

            if all_feats_std is not None:
                feats_std = all_feats_std[idx_arr]
            else:
                grp_s = df_v.iloc[idx_arr]
                feats_df = compute_column_sequence_features(
                    depths=depths,
                    z_msl=grp_s["z_msl"].values,
                    vp=grp_s["vp_ms"].values,
                    vs=grp_s["vs_ms"].values,
                    vp_vs=grp_s["vp_vs_ratio"].values,
                    poisson=grp_s["poisson_ratio"].values,
                    x_twd97=x97,
                    y_twd97=y97,
                )
                feats_std = self.extractor.scaler.transform(
                    feats_df[self.extractor.feature_names].values
                ).astype(np.float32)

            knn_prior = self.extractor.compute_knn_prior_for_column(
                depths=depths,
                x_twd97=x97,
                y_twd97=y97,
                exclude_station_id=str(st_id),
            ).astype(np.float32)

            norm_petro = all_norm_petro[idx_arr]
            feats_teacher = np.concatenate([feats_std, norm_petro], axis=-1).astype(np.float32)

            self.wells.append({
                "station_id": str(st_id),
                "x_std": feats_std,
                "x_teacher": feats_teacher,
                "knn_prior": knn_prior,
                "y_l2": all_l2[idx_arr],
                "y_l1": all_l1[idx_arr],
                "targets_petro": norm_petro[:, :2].astype(np.float32),
                "has_petro": all_has_petro[idx_arr],
                "depths": depths,
                "length": len(depths),
            })

        self.wells.sort(key=lambda w: w["length"])

    def shuffle_buckets(self, bucket_size: int = 64, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.wells.sort(key=lambda w: (w["length"] // 4, float(rng.random())))
        n = len(self.wells)
        chunks = [self.wells[i : min(i + bucket_size, n)] for i in range(0, n, bucket_size)]
        order = rng.permutation(len(chunks))
        self.wells = [w for c_i in order for w in chunks[c_i]]

    def __len__(self) -> int:
        return len(self.wells)

    def __getitem__(self, idx: int) -> dict:
        return self.wells[idx]


def collate_distill_sequences(batch: list[dict]) -> dict:
    batch_size = len(batch)
    lengths = [b["length"] for b in batch]
    max_t = max(lengths)

    x_std = np.zeros((batch_size, max_t, 14), dtype=np.float32)
    x_teacher = np.zeros((batch_size, max_t, 17), dtype=np.float32)
    knn_prior = np.zeros((batch_size, max_t, 7), dtype=np.float32)
    y_l2 = np.zeros((batch_size, max_t), dtype=np.int64)
    y_l1 = np.zeros((batch_size, max_t), dtype=np.int64)
    targets_petro = np.zeros((batch_size, max_t, 2), dtype=np.float32)
    mask = np.zeros((batch_size, max_t), dtype=bool)
    petro_mask = np.zeros((batch_size, max_t), dtype=bool)
    depths = np.zeros((batch_size, max_t), dtype=np.float32)

    for i, b in enumerate(batch):
        t = b["length"]
        x_std[i, :t] = b["x_std"]
        x_teacher[i, :t] = b["x_teacher"]
        knn_prior[i, :t] = b["knn_prior"]
        y_l2[i, :t] = b["y_l2"]
        y_l1[i, :t] = b["y_l1"]
        targets_petro[i, :t] = b["targets_petro"]
        mask[i, :t] = True
        petro_mask[i, :t] = b["has_petro"]
        depths[i, :t] = b["depths"]

    return {
        "x_std": torch.from_numpy(x_std),
        "x_teacher": torch.from_numpy(x_teacher),
        "knn_prior": torch.from_numpy(knn_prior),
        "y_l2": torch.from_numpy(y_l2),
        "y_l1": torch.from_numpy(y_l1),
        "targets_petro": torch.from_numpy(targets_petro),
        "mask": torch.from_numpy(mask),
        "petro_mask": torch.from_numpy(petro_mask),
        "depths": torch.from_numpy(depths),
        "lengths": lengths,
    }


def _compute_seq_metrics_from_preds(
    all_true_idx: list[int],
    all_pred_idx: list[int],
    total_trans: int,
    total_depth_m: float,
    total_noise: int,
) -> dict:
    if not all_true_idx:
        return {"acc_l2": 0.0, "acc_l1": 0.0, "macro_f1": 0.0, "trans_per_100m": 0.0, "isolated_noise": 0}
    y_true_l2 = [INV_CLASS_MAP[i] for i in all_true_idx]
    y_pred_l2 = [INV_CLASS_MAP[i] for i in all_pred_idx]
    y_true_l1 = [L2_TO_L1.get(c, 0) for c in y_true_l2]
    y_pred_l1 = [L2_TO_L1.get(c, 0) for c in y_pred_l2]
    return {
        "acc_l2": float(accuracy_score(y_true_l2, y_pred_l2) * 100.0),
        "acc_l1": float(accuracy_score(y_true_l1, y_pred_l1) * 100.0),
        "macro_f1": float(f1_score(y_true_l2, y_pred_l2, average="macro", zero_division=0)),
        "trans_per_100m": float((total_trans / max(1.0, total_depth_m)) * 100.0),
        "isolated_noise": int(total_noise),
    }


def evaluate_teacher_loader(model: PetrophysicsTeacher, val_loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_true, all_pred = [], []
    total_trans = 0
    total_depth_m = 0.0
    total_noise = 0
    with torch.no_grad():
        for batch in val_loader:
            x_t = batch["x_teacher"].to(device)
            kp = batch["knn_prior"].to(device)
            lengths = batch["lengths"]
            y_true_b = batch["y_l2"].numpy()
            depths_b = batch["depths"].numpy()
            logits_l2, _, _ = model(x_t, knn_prior=kp)
            preds_b = torch.argmax(logits_l2, dim=-1).cpu().numpy()
            for b in range(len(lengths)):
                t = lengths[b]
                p_seq = preds_b[b, :t]
                t_seq = y_true_b[b, :t]
                d_seq = depths_b[b, :t]
                all_true.extend(t_seq.tolist())
                all_pred.extend(p_seq.tolist())
                if len(p_seq) > 1:
                    total_trans += int(np.sum(p_seq[:-1] != p_seq[1:]))
                    total_depth_m += max(1.0, float(d_seq[-1] - d_seq[0]))
                if len(p_seq) > 2:
                    total_noise += int(np.sum((p_seq[:-2] == p_seq[2:]) & (p_seq[1:-1] != p_seq[:-2])))
    return _compute_seq_metrics_from_preds(all_true, all_pred, total_trans, total_depth_m, total_noise)


def evaluate_student_loader(
    model: DistilledStudentNet,
    val_loader: DataLoader,
    device: torch.device,
    use_crf: bool = True,
    transition_weight: float = 0.06,
    use_knn_prior: bool = True,
) -> tuple[dict, list[float], list[float], list[float], list[float]]:
    model.eval()
    all_true, all_pred = [], []
    total_trans = 0
    total_depth_m = 0.0
    total_noise = 0
    all_true_igr_norm, all_pred_igr_norm = [], []
    all_true_n64_norm, all_pred_n64_norm = [], []

    with torch.no_grad():
        for batch in val_loader:
            x_s = batch["x_std"].to(device)
            kp = batch["knn_prior"].to(device) if use_knn_prior else None
            mask_s = batch["mask"].to(device)
            petro_mask = batch["petro_mask"].numpy()
            lengths = batch["lengths"]
            y_true_b = batch["y_l2"].numpy()
            depths_b = batch["depths"].numpy()
            true_petro_b = batch["targets_petro"].numpy()

            res = model.predict(x_s, mask=mask_s, transition_weight=transition_weight, use_crf=use_crf, knn_prior=kp)
            paths = res["l2_paths"]
            pred_petro = res["pred_petro"]

            for b in range(len(lengths)):
                t = lengths[b]
                p_seq = np.array(paths[b][:t], dtype=int)
                t_seq = y_true_b[b, :t]
                d_seq = depths_b[b, :t]
                all_true.extend(t_seq.tolist())
                all_pred.extend(p_seq.tolist())
                if len(p_seq) > 1:
                    total_trans += int(np.sum(p_seq[:-1] != p_seq[1:]))
                    total_depth_m += max(1.0, float(d_seq[-1] - d_seq[0]))
                if len(p_seq) > 2:
                    total_noise += int(np.sum((p_seq[:-2] == p_seq[2:]) & (p_seq[1:-1] != p_seq[:-2])))

                valid_p_indices = np.where(petro_mask[b, :t])[0]
                if len(valid_p_indices) > 0:
                    all_true_igr_norm.extend(true_petro_b[b, valid_p_indices, 0].tolist())
                    all_pred_igr_norm.extend(pred_petro[b, valid_p_indices, 0].tolist())
                    all_true_n64_norm.extend(true_petro_b[b, valid_p_indices, 1].tolist())
                    all_pred_n64_norm.extend(pred_petro[b, valid_p_indices, 1].tolist())

    metrics = _compute_seq_metrics_from_preds(all_true, all_pred, total_trans, total_depth_m, total_noise)
    return metrics, all_true_igr_norm, all_pred_igr_norm, all_true_n64_norm, all_pred_n64_norm


def agg_5fold(fold_dicts: list[dict]) -> dict:
    keys = ["acc_l2", "acc_l1", "macro_f1", "trans_per_100m", "isolated_noise"]
    out = {}
    for k in keys:
        vals = [float(d[k]) for d in fold_dicts]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals))
        if k == "isolated_noise":
            out["isolated_noise_sum"] = int(np.sum(vals))
    return out


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parents[1]
    comb_csv = root / "data" / "processed" / "dataset_combined.csv"
    petro_csv = root / "data" / "processed" / "petrophysics_aligned_dataset.csv"
    reports_dir = root / "reports"
    models_dir = root / "models"
    for d in [reports_dir, models_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print("=========================================================================")
    print(" 啟動全臺地球物理電測監督預訓練與知識特徵蒸餾 (Zero-Leakage 5-Fold)")
    print("=========================================================================")

    df_comb = pd.read_csv(comb_csv)
    df_comb = df_comb[df_comb["lithology_id"].isin(VALID_CLASSES)].copy().reset_index(drop=True)

    # 僅依單井自身深度/座標計算無跨井洩漏之單井時序衍生特徵
    base_ext = SequenceFeatureExtractor(l2_classes=VALID_CLASSES)
    df_comb = base_ext.enrich_dataframe(df_comb)

    df_p = pd.read_csv(petro_csv, usecols=["station", "depth_m", "i_gr", "n64", "v_shale"])
    df_p = df_p.sort_values("depth_m").reset_index(drop=True)
    petro_wells = set(df_p["station"].unique())

    print(f"   融合資料集: {len(df_comb):,} 筆樣本 (來自 {df_comb['station_id'].nunique():,} 口井)")
    print(f"   電測資料庫: {len(df_p):,} 筆深度記錄 (來自 {len(petro_wells)} 口觀測井)")

    df_comb["station"] = df_comb["station_id"]
    df_comb_sorted = df_comb.sort_values("depth_m").reset_index(drop=True)
    df_aligned = pd.merge_asof(
        df_comb_sorted, df_p, on="depth_m", by="station", direction="nearest", tolerance=1.0
    )
    df_aligned["has_petro"] = df_aligned["i_gr"].notna() & df_aligned["n64"].notna()

    n_petro_samples = int(df_aligned["has_petro"].sum())
    n_petro_wells = int(df_aligned.loc[df_aligned["has_petro"], "station_id"].nunique())
    print(f"   對齊成功: {n_petro_samples:,} 筆樣本 (來自 {n_petro_wells} 口深水井) 具備電測監督")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   運算裝置: {device}")

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df_aligned, groups=df_aligned["station_id"]))

    per_fold_records = []
    petro_base_folds, petro_teacher_folds, petro_distill_folds = [], [], []
    full_base_folds, full_distill_folds = [], []
    r2_igr_folds, rmse_igr_folds, r2_n64_folds, rmse_n64_folds = [], [], [], []
    best_distill_f1 = -1.0
    best_oof_igr = ([], [])

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        f_t0 = time.time()
        print(f"\n==================== Fold {fold_idx + 1}/5 (Zero-Leakage) ====================")
        df_tr = df_aligned.iloc[tr_idx].copy().reset_index(drop=True)
        df_val = df_aligned.iloc[val_idx].copy().reset_index(drop=True)

        tr_wells = set(df_tr["station_id"].unique())
        val_wells = set(df_val["station_id"].unique())
        assert tr_wells.isdisjoint(val_wells), "Detected station leakage between train and val!"

        # 折內計算電測中位數填補與標準化（嚴禁看驗證折）
        tr_has_petro = df_tr["has_petro"].values
        med_igr = float(df_tr.loc[tr_has_petro, "i_gr"].median()) if tr_has_petro.any() else 0.5
        med_n64 = float(df_tr.loc[tr_has_petro, "n64"].median()) if tr_has_petro.any() else 35.0
        med_vsh = float(df_tr.loc[tr_has_petro, "v_shale"].median()) if tr_has_petro.any() else 0.2

        for d_sub in (df_tr, df_val):
            d_sub["i_gr_filled"] = np.clip(d_sub["i_gr"].fillna(med_igr).values, 0.0, 1.0)
            d_sub["log_n64_filled"] = np.log10(np.clip(d_sub["n64"].fillna(med_n64).values, 1.0, 1000.0))
            d_sub["v_shale_filled"] = np.clip(d_sub["v_shale"].fillna(med_vsh).values, 0.0, 1.0)

        ext_fold = SequenceFeatureExtractor(l2_classes=VALID_CLASSES).fit(df_tr)
        petro_scaler = StandardScaler().fit(
            df_tr.loc[tr_has_petro, ["i_gr_filled", "log_n64_filled", "v_shale_filled"]].values
        )

        # 折內經驗轉移矩陣
        empirical_trans = np.zeros((len(VALID_CLASSES), len(VALID_CLASSES)), dtype=float)
        for _, grp in df_tr.groupby("station_id", sort=False):
            seq = grp.sort_values("depth_m")["lithology_id"].values
            for i in range(len(seq) - 1):
                s, d = seq[i], seq[i + 1]
                if s in CLASS_MAP and d in CLASS_MAP:
                    empirical_trans[CLASS_MAP[s], CLASS_MAP[d]] += 1.0

        # 折內資料集
        df_tr_petro = df_tr[df_tr["station_id"].isin(petro_wells)].copy().reset_index(drop=True)
        df_val_petro = df_val[df_val["station_id"].isin(petro_wells)].copy().reset_index(drop=True)
        assert set(df_tr_petro["station_id"]).isdisjoint(set(df_val_petro["station_id"]))

        ds_tr = DistillationSequenceDataset(df_tr, ext_fold, petro_scaler, stride=2)
        ds_val = DistillationSequenceDataset(df_val, ext_fold, petro_scaler, stride=2)
        ds_tr_petro = DistillationSequenceDataset(df_tr_petro, ext_fold, petro_scaler, stride=2)
        ds_val_petro = DistillationSequenceDataset(df_val_petro, ext_fold, petro_scaler, stride=2)

        tr_loader = DataLoader(ds_tr, batch_size=128, shuffle=False, collate_fn=collate_distill_sequences)
        val_loader = DataLoader(ds_val, batch_size=128, shuffle=False, collate_fn=collate_distill_sequences)
        tr_petro_loader = DataLoader(ds_tr_petro, batch_size=32, shuffle=False, collate_fn=collate_distill_sequences)
        val_petro_loader = DataLoader(ds_val_petro, batch_size=32, shuffle=False, collate_fn=collate_distill_sequences)

        # 1. 折內訓練 17 維電測 Teacher（僅用 df_tr_petro）
        torch.manual_seed(42 + fold_idx)
        teacher = PetrophysicsTeacher(in_features=17, cnn_channels=64, lstm_hidden=96, n_classes_l2=6, n_classes_l1=8).to(device)
        opt_teacher = torch.optim.AdamW(teacher.parameters(), lr=3e-3, weight_decay=1e-4)
        loss_teacher_fn = nn.CrossEntropyLoss()
        for ep in range(1, 9):
            teacher.train()
            ds_tr_petro.shuffle_buckets(bucket_size=32, seed=42 + fold_idx * 100 + ep)
            for batch in tr_petro_loader:
                x_t = batch["x_teacher"].to(device)
                kp_t = batch["knn_prior"].to(device)
                y_t = batch["y_l2"].to(device)
                mask_t = batch["mask"].to(device)
                logits_l2, _, _ = teacher(x_t, knn_prior=kp_t)
                loss = loss_teacher_fn(logits_l2[mask_t], y_t[mask_t])
                opt_teacher.zero_grad()
                loss.backward()
                opt_teacher.step()
        teacher.eval()
        m_teacher_petro = evaluate_teacher_loader(teacher, val_petro_loader, device)

        # 2. 折內訓練無蒸餾 14 維基線 Student
        torch.manual_seed(42 + fold_idx)
        base_student = DistilledStudentNet(in_features=14, cnn_channels=64, lstm_hidden=96, n_classes_l2=6, n_classes_l1=8).to(device)
        base_student.bind_extractor(ext_fold)
        with torch.no_grad():
            base_student.knn_prior_weight.fill_(0.85)
        opt_base = torch.optim.AdamW(base_student.parameters(), lr=2.5e-3, weight_decay=1e-4)
        loss_base_fn = nn.CrossEntropyLoss()
        for ep in range(1, 6):
            base_student.train()
            ds_tr.shuffle_buckets(bucket_size=128, seed=142 + fold_idx * 100 + ep)
            for batch in tr_loader:
                x_s = batch["x_std"].to(device)
                kp_s = batch["knn_prior"].to(device)
                y_s = batch["y_l2"].to(device)
                mask_s = batch["mask"].to(device)
                out_s = base_student(x_s, knn_prior=kp_s)
                loss = loss_base_fn(out_s["logits_l2"][mask_s], y_s[mask_s])
                opt_base.zero_grad()
                loss.backward()
                opt_base.step()

        m_base_petro, _, _, _, _ = evaluate_student_loader(base_student, val_petro_loader, device, use_crf=False)
        m_base_full, _, _, _, _ = evaluate_student_loader(base_student, val_loader, device, use_crf=False)

        # 3. 折內訓練蒸餾 14 維 Student
        torch.manual_seed(42 + fold_idx)
        distill_student = DistilledStudentNet(in_features=14, cnn_channels=64, lstm_hidden=96, n_classes_l2=6, n_classes_l1=8).to(device)
        distill_student.bind_extractor(ext_fold)
        distill_student.crf.init_from_empirical_matrix(
            empirical_trans, scale=0.4, temperature=1.5, laplace_smoothing=1.0, diag_decay=0.25
        )
        opt_distill = torch.optim.AdamW(distill_student.parameters(), lr=2.8e-3, weight_decay=1e-4)
        distill_loss_fn = DistillationLoss(temperature=2.5, weight_ce=1.0, weight_kd=0.85, weight_aux_petro=0.8, weight_crf=0.15)

        for ep in range(1, 9):
            distill_student.train()
            ds_tr.shuffle_buckets(bucket_size=128, seed=242 + fold_idx * 100 + ep)
            for batch in tr_loader:
                x_s = batch["x_std"].to(device)
                x_t = batch["x_teacher"].to(device)
                kp_s = batch["knn_prior"].to(device)
                y_s = batch["y_l2"].to(device)
                targets_p = batch["targets_petro"].to(device)
                mask_s = batch["mask"].to(device)
                petro_mask = batch["petro_mask"].to(device)

                with torch.no_grad():
                    t_logits_l2, _, _ = teacher(x_t, knn_prior=kp_s)
                s_out = distill_student(x_s, knn_prior=kp_s)
                loss_dict = distill_loss_fn(
                    student_logits_l2=s_out["logits_l2"],
                    teacher_logits_l2=t_logits_l2,
                    student_pred_petro=s_out["pred_petro"],
                    true_petro=targets_p,
                    targets_l2=y_s,
                    mask=mask_s,
                    petro_mask=petro_mask,
                    crf_module=distill_student.crf,
                )
                opt_distill.zero_grad()
                loss_dict["loss"].backward()
                nn.utils.clip_grad_norm_(distill_student.parameters(), max_norm=2.0)
                opt_distill.step()

            for p_batch in tr_petro_loader:
                x_p = p_batch["x_std"].to(device)
                kp_p = p_batch["knn_prior"].to(device)
                t_p = p_batch["targets_petro"].to(device)
                m_p = (p_batch["mask"] & p_batch["petro_mask"]).to(device)
                if not m_p.any():
                    continue
                s_out_p = distill_student(x_p, knn_prior=kp_p)
                loss_p_head = nn.functional.mse_loss(s_out_p["pred_petro"][m_p], t_p[m_p])
                opt_distill.zero_grad()
                loss_p_head.backward()
                opt_distill.step()

        m_dist_petro, t_igr_n, p_igr_n, t_n64_n, p_n64_n = evaluate_student_loader(
            distill_student, val_petro_loader, device, use_crf=True, transition_weight=0.06
        )
        m_dist_full, _, _, _, _ = evaluate_student_loader(
            distill_student, val_loader, device, use_crf=True, transition_weight=0.06
        )

        mean_igr, scale_igr = float(petro_scaler.mean_[0]), float(petro_scaler.scale_[0])
        mean_n64, scale_n64 = float(petro_scaler.mean_[1]), float(petro_scaler.scale_[1])
        true_igr_phys = np.array(t_igr_n) * scale_igr + mean_igr
        pred_igr_phys = np.clip(np.array(p_igr_n) * scale_igr + mean_igr, 0.0, 1.0)
        true_n64_phys = np.array(t_n64_n) * scale_n64 + mean_n64
        pred_n64_phys = np.clip(np.array(p_n64_n) * scale_n64 + mean_n64, 0.0, 3.0)

        r2_igr = float(r2_score(true_igr_phys, pred_igr_phys)) if len(true_igr_phys) > 1 else 0.0
        r2_n64 = float(r2_score(true_n64_phys, pred_n64_phys)) if len(true_n64_phys) > 1 else 0.0
        rmse_igr = float(np.sqrt(mean_squared_error(true_igr_phys, pred_igr_phys))) if len(true_igr_phys) > 1 else 0.0
        rmse_n64 = float(np.sqrt(mean_squared_error(true_n64_phys, pred_n64_phys))) if len(true_n64_phys) > 1 else 0.0

        petro_base_folds.append(m_base_petro)
        petro_teacher_folds.append(m_teacher_petro)
        petro_distill_folds.append(m_dist_petro)
        full_base_folds.append(m_base_full)
        full_distill_folds.append(m_dist_full)
        r2_igr_folds.append(r2_igr)
        rmse_igr_folds.append(rmse_igr)
        r2_n64_folds.append(r2_n64)
        rmse_n64_folds.append(rmse_n64)

        per_fold_records.append({
            "fold": fold_idx + 1,
            "n_val_petro_wells": len(ds_val_petro),
            "n_val_all_wells": len(ds_val),
            "petro_subset": {
                "baseline_student": m_base_petro,
                "teacher_17d": m_teacher_petro,
                "distilled_student": m_dist_petro,
                "r2_i_gr": r2_igr,
                "rmse_i_gr": rmse_igr,
                "r2_log_n64": r2_n64,
                "rmse_log_n64": rmse_n64,
            },
            "full_island": {
                "baseline_student": m_base_full,
                "distilled_student": m_dist_full,
            },
        })

        print(
            f"  [Fold {fold_idx+1} Petro OOF ({len(ds_val_petro)}井)] "
            f"Base: {m_base_petro['acc_l2']:.2f}% (F1 {m_base_petro['macro_f1']:.4f}) | "
            f"Teacher: {m_teacher_petro['acc_l2']:.2f}% (F1 {m_teacher_petro['macro_f1']:.4f}) | "
            f"Distill: {m_dist_petro['acc_l2']:.2f}% (F1 {m_dist_petro['macro_f1']:.4f})"
        )
        print(
            f"  [Fold {fold_idx+1} Full-Island ({len(ds_val)}井)] "
            f"Base: {m_base_full['acc_l2']:.2f}% (F1 {m_base_full['macro_f1']:.4f}) | "
            f"Distill: {m_dist_full['acc_l2']:.2f}% (F1 {m_dist_full['macro_f1']:.4f}) "
            f"| elapsed {time.time() - f_t0:.1f}s"
        )

        if m_dist_petro["macro_f1"] > best_distill_f1:
            best_distill_f1 = m_dist_petro["macro_f1"]
            best_oof_igr = (true_igr_phys.tolist(), pred_igr_phys.tolist())
            torch.save({
                "model_state_dict": distill_student.state_dict(),
                "extractor_state": ext_fold.get_state(),
                "scaler_state": ext_fold.get_state(),
                "petro_scaler": {"mean": petro_scaler.mean_.tolist(), "scale": petro_scaler.scale_.tolist()},
                "l2_classes": VALID_CLASSES,
                "metrics": m_dist_petro,
            }, models_dir / "well_seq_net_distilled.pt")

    petro_base_agg = agg_5fold(petro_base_folds)
    petro_teacher_agg = agg_5fold(petro_teacher_folds)
    petro_distill_agg = agg_5fold(petro_distill_folds)
    full_base_agg = agg_5fold(full_base_folds)
    full_distill_agg = agg_5fold(full_distill_folds)

    summary = {
        "leakage_free_verified": True,
        "n_folds": 5,
        "dataset_alignment": {
            "total_samples": len(df_aligned),
            "total_wells": int(df_aligned["station_id"].nunique()),
            "petrophysics_samples": n_petro_samples,
            "petrophysics_wells": n_petro_wells,
            "wireline_features": ["i_gr", "log_n64", "v_shale"],
        },
        "benchmark_comparison": {
            "baseline_student": {
                "acc_l2": petro_base_agg["acc_l2_mean"],
                "acc_l1": petro_base_agg["acc_l1_mean"],
                "macro_f1": petro_base_agg["macro_f1_mean"],
                "trans_per_100m": petro_base_agg["trans_per_100m_mean"],
                "isolated_noise": petro_base_agg["isolated_noise_sum"],
            },
            "teacher_17d": {
                "acc_l2": petro_teacher_agg["acc_l2_mean"],
                "acc_l1": petro_teacher_agg["acc_l1_mean"],
                "macro_f1": petro_teacher_agg["macro_f1_mean"],
                "trans_per_100m": petro_teacher_agg["trans_per_100m_mean"],
                "isolated_noise": petro_teacher_agg["isolated_noise_sum"],
            },
            "distilled_student": {
                "acc_l2": petro_distill_agg["acc_l2_mean"],
                "acc_l1": petro_distill_agg["acc_l1_mean"],
                "macro_f1": petro_distill_agg["macro_f1_mean"],
                "trans_per_100m": petro_distill_agg["trans_per_100m_mean"],
                "isolated_noise": petro_distill_agg["isolated_noise_sum"],
            },
            "accuracy_delta": petro_distill_agg["acc_l2_mean"] - petro_base_agg["acc_l2_mean"],
            "f1_delta": petro_distill_agg["macro_f1_mean"] - petro_base_agg["macro_f1_mean"],
        },
        "5fold_petro_wells_summary": {
            "baseline_student": petro_base_agg,
            "teacher_17d": petro_teacher_agg,
            "distilled_student": petro_distill_agg,
        },
        "5fold_full_island_summary": {
            "baseline_student": full_base_agg,
            "distilled_student": full_distill_agg,
        },
        "pseudo_petrophysics_reconstruction": {
            "r2_i_gr": float(np.mean(r2_igr_folds)),
            "rmse_i_gr": float(np.mean(rmse_igr_folds)),
            "r2_log_n64": float(np.mean(r2_n64_folds)),
            "rmse_log_n64": float(np.mean(rmse_n64_folds)),
        },
        "per_fold_metrics": per_fold_records,
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    metrics_json_path = reports_dir / "distillation_benchmark_metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    report_text = f"""========================================================================================
  全臺地球物理電測監督預訓練與知識特徵蒸餾 (Zero-Leakage 5-Fold 乾淨重跑報告)
========================================================================================
資料規模: {len(df_aligned):,} 筆樣本 ({df_aligned['station_id'].nunique():,} 井) | 電測井: {n_petro_wells} 口 ({n_petro_samples:,} 筆)

[1] 384 口電測井 5-Fold OOF 平均表現 (Zero-Leakage):
  - 未蒸餾 14D Student: L2 Acc = {petro_base_agg['acc_l2_mean']:.2f}% ± {petro_base_agg['acc_l2_std']:.2f}%, L1 Acc = {petro_base_agg['acc_l1_mean']:.2f}%, Macro-F1 = {petro_base_agg['macro_f1_mean']:.4f}, 換層 = {petro_base_agg['trans_per_100m_mean']:.2f}/100m
  - 17D 電測 Teacher:   L2 Acc = {petro_teacher_agg['acc_l2_mean']:.2f}% ± {petro_teacher_agg['acc_l2_std']:.2f}%, L1 Acc = {petro_teacher_agg['acc_l1_mean']:.2f}%, Macro-F1 = {petro_teacher_agg['macro_f1_mean']:.4f}, 換層 = {petro_teacher_agg['trans_per_100m_mean']:.2f}/100m
  - 蒸餾後 14D Student: L2 Acc = {petro_distill_agg['acc_l2_mean']:.2f}% ± {petro_distill_agg['acc_l2_std']:.2f}%, L1 Acc = {petro_distill_agg['acc_l1_mean']:.2f}%, Macro-F1 = {petro_distill_agg['macro_f1_mean']:.4f}, 換層 = {petro_distill_agg['trans_per_100m_mean']:.2f}/100m

[2] 全島 {df_aligned['station_id'].nunique():,} 口井 5-Fold OOF 平均表現 (Zero-Leakage):
  - 未蒸餾 14D Student: L2 Acc = {full_base_agg['acc_l2_mean']:.2f}%, L1 Acc = {full_base_agg['acc_l1_mean']:.2f}%, Macro-F1 = {full_base_agg['macro_f1_mean']:.4f}
  - 蒸餾後 14D Student: L2 Acc = {full_distill_agg['acc_l2_mean']:.2f}%, L1 Acc = {full_distill_agg['acc_l1_mean']:.2f}%, Macro-F1 = {full_distill_agg['macro_f1_mean']:.4f}

[3] 虛擬電測重構 (5-Fold 平均):
  - I_GR R^2 = {summary['pseudo_petrophysics_reconstruction']['r2_i_gr']:.4f} (RMSE = {summary['pseudo_petrophysics_reconstruction']['rmse_i_gr']:.4f})
  - log10(N64) R^2 = {summary['pseudo_petrophysics_reconstruction']['r2_log_n64']:.4f} (RMSE = {summary['pseudo_petrophysics_reconstruction']['rmse_log_n64']:.4f})
"""
    (reports_dir / "distillation_benchmark_report.txt").write_text(report_text, encoding="utf-8")
    print("\n" + report_text)

    # 繪圖
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    models_lbl = ["No-KD Student", "17D Teacher", "Distilled Student"]
    accs = [petro_base_agg["acc_l2_mean"], petro_teacher_agg["acc_l2_mean"], petro_distill_agg["acc_l2_mean"]]
    f1s = [petro_base_agg["macro_f1_mean"] * 100.0, petro_teacher_agg["macro_f1_mean"] * 100.0, petro_distill_agg["macro_f1_mean"] * 100.0]
    x = np.arange(len(models_lbl))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, accs, w, label="L2 Facies Accuracy (%)", color="#4682B4")
    b2 = axes[0].bar(x + w / 2, f1s, w, label="Macro F1 (x100)", color="#2E8B57")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models_lbl)
    axes[0].set_ylim(0, max(accs) * 1.22)
    axes[0].set_title("Zero-Leakage 5-Fold Wireline Distillation (384 Wells)")
    axes[0].legend()
    for b in list(b1) + list(b2):
        axes[0].annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom", fontsize=9)

    if len(best_oof_igr[0]) > 50:
        ti = np.array(best_oof_igr[0])
        pi = np.array(best_oof_igr[1])
        np.random.seed(42)
        si = np.random.choice(len(ti), size=min(600, len(ti)), replace=False)
        axes[1].scatter(ti[si], pi[si], alpha=0.5, color="#FF8C00", s=18)
        axes[1].plot([0, 1], [0, 1], "r--")
        axes[1].set_title(f"Pseudo I_GR (5-Fold R2={summary['pseudo_petrophysics_reconstruction']['r2_i_gr']:.3f})")
    plt.tight_layout()
    plt.savefig(reports_dir / "distillation_accuracy_comparison.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
