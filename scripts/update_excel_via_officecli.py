"""Update a clean copy of the original Excel workbook using officecli.

Preserves ALL original Excel styles, borders, dynamic formulas, and native Excel
charts while updating every stale cell, formula reference, chart label, and
embedded figure strictly from 01_clean_data/ and fixed wave_propagator.py.

Does NOT modify TAGES-Evo/docs/國際科展作品說明書_圖表與數據彙整.xlsx!
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = REPO_ROOT.parent
SRC_XLSX = REPO_ROOT / "docs" / "國際科展作品說明書_圖表與數據彙整.xlsx"
BUNDLE_DIR = WORK_ROOT / "tisf_clean_poster_bundle"
DATA_DIR = BUNDLE_DIR / "01_clean_data"
CHARTS_DIR = BUNDLE_DIR / "02_poster_charts_300dpi"
MAPS_DIR = BUNDLE_DIR / "03_basin_maps_300dpi"
TABLES_DIR = BUNDLE_DIR / "04_clean_tables_and_excel"
META_DIR = BUNDLE_DIR / "05_poster_summary_and_manifest"
DST_XLSX = TABLES_DIR / "國際科展作品說明書_圖表與數據彙整_乾淨修正版.xlsx"
BATCH_JSON = META_DIR / "_officecli_excel_batch.json"

sys.path.insert(0, str(REPO_ROOT / "src"))
from tages.seismic.wave_propagator import compute_haskell_transfer_function

BASIN_KEY_BY_ZH = {
    "嘉南平原": "chianan",
    "濁水溪沖積扇": "zhuoshui",
    "臺北盆地": "taipei",
    "臺中盆地": "taichung",
    "屏東平原": "pingtung",
    "蘭陽平原": "yilan",
}


def run_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    res = subprocess.run(["officecli", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and res.returncode != 0:
        raise RuntimeError(f"officecli failed ({res.returncode}): {' '.join(args)}\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    return res


def cell_val(sheet: str, ref: str, value) -> dict:
    return {"command": "set", "path": f"/{sheet}/{ref}", "props": {"value": value}}


def cell_formula(sheet: str, ref: str, formula: str) -> dict:
    return {"command": "set", "path": f"/{sheet}/{ref}", "props": {"formula": formula}}


def cell_style(sheet: str, ref: str, **props) -> dict:
    return {"command": "set", "path": f"/{sheet}/{ref}", "props": props}


def read_sheet_col(xlsx_path: Path, sheet: str, col_letter: str, start_row: int, end_row: int) -> dict[int, str]:
    """Read existing labels via officecli get so updates map dynamically."""
    out = {}
    for r in range(start_row, end_row + 1):
        res = run_cli("get", str(xlsx_path), f"/{sheet}/{col_letter}{r}", "--json", check=False)
        if res.returncode == 0 and res.stdout.strip():
            try:
                data = json.loads(res.stdout)
                results = data.get("data", {}).get("results", [])
                if results:
                    val = results[0].get("text", "")
                else:
                    val = data.get("data", {}).get("text", "")
                if str(val).strip():
                    out[r] = str(val).strip()
            except Exception:
                pass
    expected = end_row - start_row + 1
    assert len(out) == expected, f"Expected {expected} rows in {sheet}!{col_letter}{start_row}:{col_letter}{end_row}, got {len(out)}: {out}"
    return out


def compute_three_facies_25pts() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute exact 1D viscoelastic |H(f)| at 25 frequencies (0.2-6.0 Hz) including exact peaks."""
    # Exact fundamental peaks for (55,160,1.85,18), (45,220,1.95,25), (35,420,2.15,35)
    t8 = pd.read_csv(TABLES_DIR / "table08_three_facies_transfer_functions.csv")
    base_freqs = np.array([
        0.20, 0.40, 0.55, 0.72, 0.90, 1.05, 1.22, 1.40, 1.65, 1.90,
        2.15, 2.40, 2.65, 2.97, 3.25, 3.50, 3.65, 3.90, 4.20, 4.50,
        4.80, 5.05, 5.35, 5.70, 6.00,
    ])
    assert len(base_freqs) == 25

    cfgs = {
        "clay": (55.0, 160.0, 1.85, 18.0),
        "sand": (45.0, 220.0, 1.95, 25.0),
        "gravel": (35.0, 420.0, 2.15, 35.0),
    }
    curves = {}
    for k, (h, vs, rho, qs) in cfgs.items():
        hk = compute_haskell_transfer_function(
            thicknesses=[h], vs=[vs], densities=[rho], qs=[qs],
            vs_bedrock=760.0, density_bedrock=2.35, qs_bedrock=65.0,
            freq_range=(0.2, 6.0), n_freqs=600,
        )
        curves[k] = np.interp(base_freqs, hk["freqs"], hk["amplification"])
    assert len(t8) == 3
    return base_freqs, curves


def refresh_manifest() -> None:
    entries = []
    for p in sorted(BUNDLE_DIR.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(BUNDLE_DIR).as_posix()
        if rel in ("05_poster_summary_and_manifest/MANIFEST.json", "05_poster_summary_and_manifest/_officecli_excel_batch.json"):
            continue
        if rel.endswith(".xlsx") and "乾淨修正版" in rel:
            gen = "TAGES-Evo/scripts/update_excel_via_officecli.py (via officecli)"
        elif rel.startswith("01_clean_data/"):
            gen = "01_clean_data copy"
        else:
            gen = "TAGES-Evo/scripts/generate_clean_poster_bundle.py"
        entries.append({
            "relative_path": rel,
            "size_bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "generator_script": gen,
        })
    manifest = {
        "bundle_root": str(BUNDLE_DIR),
        "git_branch": "fix/audit-clean-rerun",
        "source_snapshot": "01_clean_data/",
        "source_volume": "TAGES-Evo/data/processed/taiwan_basins_dense.npz",
        "file_count": len(entries),
        "files": entries,
    }
    (META_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    assert SRC_XLSX.exists(), f"Missing original Excel: {SRC_XLSX}"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Copying original Excel template to isolated bundle...")
    shutil.copy2(SRC_XLSX, DST_XLSX)

    # Load clean data dynamically
    school = json.loads((DATA_DIR / "school_borehole_integration_metrics.json").read_text(encoding="utf-8"))
    dist = json.loads((DATA_DIR / "distillation_benchmark_metrics.json").read_text(encoding="utf-8"))
    tsmip_m = json.loads((DATA_DIR / "tsmip_closed_loop_metrics.json").read_text(encoding="utf-8"))
    mb = json.loads((DATA_DIR / "taiwan_all_basins_microzonation_metrics.json").read_text(encoding="utf-8"))
    df_summ = pd.read_csv(DATA_DIR / "tsmip_closed_loop_summary.csv")
    df_t6 = pd.read_csv(TABLES_DIR / "table06_egdt_32_stations_verified.csv")
    df_t8 = pd.read_csv(TABLES_DIR / "table08_three_facies_transfer_functions.csv")
    df_t9 = pd.read_csv(TABLES_DIR / "table09_t0_correlations_verified.csv")

    summ_by_code = {str(r["station_code"]): r for _, r in df_summ.iterrows()}
    t6_by_code = {str(r["測站代碼"]): r for _, r in df_t6.iterrows()}

    # Compute exact correlation stats for Table 9A
    t0_obs = 1.0 / df_summ["f0_obs_hz"].values
    f0_obs = df_summ["f0_obs_hz"].values
    f0_pred = df_summ["f0_voxel_hz"].values
    z1_0 = df_summ["z1_0_egdt_m"].values
    h_sed = df_summ["sediment_depth_lit_m"].values
    vs30 = df_summ["vs30_obs_ms"].values
    rz1, pz1 = stats.pearsonr(z1_0, t0_obs)
    rhoz1, _ = stats.spearmanr(z1_0, t0_obs)
    rhs, phs = stats.pearsonr(h_sed, t0_obs)
    rhohs, _ = stats.spearmanr(h_sed, t0_obs)
    rf0, pf0 = stats.pearsonr(f0_pred, f0_obs)
    rhof0, _ = stats.spearmanr(f0_pred, f0_obs)
    rvs, pvs = stats.pearsonr(vs30, t0_obs)
    rhovs, _ = stats.spearmanr(vs30, t0_obs)

    # Read existing keys dynamically from the copied Excel
    print("[2/5] Reading row mappings from copied workbook via officecli...")
    t6_codes = read_sheet_col(DST_XLSX, "表6_圖9至10_32強震站驗證", "A", 4, 35)
    t7_names = read_sheet_col(DST_XLSX, "表7_六大盆地場址效應彙整", "A", 4, 9)
    t8_codes = read_sheet_col(DST_XLSX, "表8_圖18至19_邊緣與反應譜", "H", 4, 35)
    t9_codes = read_sheet_col(DST_XLSX, "表9_圖20至21_Z1.0與相關性", "H", 4, 35)

    cmds: list[dict] = []

    # ── Sheet 1: 00_總覽與目錄 ──
    s0 = "00_總覽與目錄"
    vox = tsmip_m["f0_voxel_vs_obs"]
    qwl = tsmip_m["quarter_wavelength_vs_obs"]
    cmds += [
        cell_val(s0, "C13", "384 口井 5-Fold 零洩漏電測知識蒸餾（17維教師 → 14維學生）指標對比圖"),
        cell_val(s0, "E20", f"Excel 原生繪製 (r = {vox['pearson_r']:.4f}, R² = {vox['r2']:.4f}, RMSE = {vox['rmse_hz']:.3f} Hz)"),
        cell_val(s0, "C25", "三大代表性沉積相之一維黏彈性理論傳遞函數 |H(f)| 曲線圖（修正阻尼符號）"),
        cell_val(s0, "C26", "深部基盤 Z1.0、沉積厚度 H_sed 與淺層 Vs30 對 T0 之相關性比較（雙因子共同控制）"),
        cell_val(s0, "E26", f"Vs30 r = {rvs:.4f} / Z1.0 r = {rz1:+.4f}"),
    ]

    # ── Sheet 2: 表3_圖4_模型消融與盲測 (native BarChart auto-updates from B4:D8) ──
    s3 = "表3_圖4_模型消融與盲測"
    comb = school["5fold_groupkfold_combined"]
    sp = school["spatial_block_cv"]
    ev_s = school["school_boreholes_evaluation"]
    cmds += [
        cell_val(s3, "D4", round(comb["seqnet"]["acc_l2_mean"], 2)),
        cell_val(s3, "D5", round(comb["seqnet"]["acc_l1_mean"], 2)),
        cell_val(s3, "D6", round(comb["seqnet"]["macro_f1_mean"] * 100.0, 2)),
        cell_val(s3, "D7", round(ev_s["combined_oof_seqnet_acc"], 2)),
        cell_val(s3, "A8", "15 km 空間區塊 5 折盲測 (融合 30,390 井, %)"),
        cell_val(s3, "B8", round(sp["combined_rf"]["acc_l2_mean"], 2)),
        cell_val(s3, "C8", round(sp["combined_rf"]["acc_l2_mean"], 2)),
        cell_val(s3, "D8", round(sp["combined_seqnet"]["acc_l2_mean"], 2)),
        cell_val(s3, "D12", round(comb["seqnet"]["trans_per_100m_mean"], 2)),
        # Append extra clean spatial-CV comparison rows
        cell_val(s3, "A13", "15 km 空間區塊 5 折盲測 (基準 422 井, %)"),
        cell_val(s3, "B13", round(sp["baseline_rf"]["acc_l2_mean"], 2)),
        cell_val(s3, "C13", round(sp["baseline_rf"]["acc_l2_mean"], 2)),
        cell_val(s3, "D13", round(sp["baseline_seqnet"]["acc_l2_mean"], 2)),
        cell_formula(s3, "E13", "D13-B13"),
        cell_val(s3, "A14", "15 km 空間區塊孤立跳變 (融合 30,390 井, 處)"),
        cell_val(s3, "B14", int(sp["combined_rf"]["isolated_noise_total"])),
        cell_val(s3, "C14", int(sp["combined_rf"]["isolated_noise_total"])),
        cell_val(s3, "D14", int(sp["combined_seqnet"]["isolated_noise_total"])),
        cell_formula(s3, "E14", "D14-B14"),
        cell_style(s3, "B13:E13", numFmt="0.00"),
        cell_style(s3, "B14:E14", numFmt="#,##0"),
    ]

    # ── Sheet 3: 表4_圖5_電測蒸餾與少數類 (native BarChart auto-updates from B14:D16) ──
    s4 = "表4_圖5_電測蒸餾與少數類"
    ps = dist["5fold_petro_wells_summary"]
    fs = dist["5fold_full_island_summary"]
    pr = dist["pseudo_petrophysics_reconstruction"]
    cmds += [
        cell_val(s4, "A12", "表 4B. 384 口井 5-Fold 零洩漏電測知識蒸餾（17維教師 → 14維學生，5 折平均 OOF）"),
        # R14 Baseline
        cell_val(s4, "B14", round(ps["baseline_student"]["acc_l2_mean"], 2)),
        cell_val(s4, "C14", round(ps["baseline_student"]["macro_f1_mean"] * 100.0, 2)),
        cell_val(s4, "D14", round(ps["baseline_student"]["trans_per_100m_mean"], 2)),
        cell_val(s4, "E14", int(ps["baseline_student"]["isolated_noise_sum"])),
        cell_val(s4, "F14", 0),
        cell_val(s4, "G14", 0),
        # R15 Teacher 17D
        cell_val(s4, "B15", round(ps["teacher_17d"]["acc_l2_mean"], 2)),
        cell_val(s4, "C15", round(ps["teacher_17d"]["macro_f1_mean"] * 100.0, 2)),
        cell_val(s4, "D15", round(ps["teacher_17d"]["trans_per_100m_mean"], 2)),
        cell_val(s4, "E15", int(ps["teacher_17d"]["isolated_noise_sum"])),
        cell_val(s4, "F15", 100),
        cell_val(s4, "G15", 100),
        # R16 Distilled Student
        cell_val(s4, "B16", round(ps["distilled_student"]["acc_l2_mean"], 2)),
        cell_val(s4, "C16", round(ps["distilled_student"]["macro_f1_mean"] * 100.0, 2)),
        cell_val(s4, "D16", round(ps["distilled_student"]["trans_per_100m_mean"], 2)),
        cell_val(s4, "E16", int(ps["distilled_student"]["isolated_noise_sum"])),
        cell_val(s4, "F16", round(pr["r2_i_gr"] * 100.0, 2)),
        cell_val(s4, "G16", round(pr["r2_log_n64"] * 100.0, 2)),
        # Full-island 30,390 zero-leakage control block (R19-R22)
        cell_val(s4, "A19", "全島 30,390 井 5-Fold 零洩漏對照 (未蒸餾 vs. 蒸餾)"),
        cell_style(s4, "A19", **{"font.bold": "true", "font.color": "1F4E79"}),
        cell_val(s4, "A20", "全島未蒸餾 14 維基線學生網路"),
        cell_val(s4, "B20", round(fs["baseline_student"]["acc_l2_mean"], 2)),
        cell_val(s4, "C20", round(fs["baseline_student"]["macro_f1_mean"] * 100.0, 2)),
        cell_val(s4, "D20", round(fs["baseline_student"]["trans_per_100m_mean"], 2)),
        cell_val(s4, "E20", int(fs["baseline_student"]["isolated_noise_sum"])),
        cell_val(s4, "A21", "全島電測知識蒸餾後 14 維學生網路"),
        cell_val(s4, "B21", round(fs["distilled_student"]["acc_l2_mean"], 2)),
        cell_val(s4, "C21", round(fs["distilled_student"]["macro_f1_mean"] * 100.0, 2)),
        cell_val(s4, "D21", round(fs["distilled_student"]["trans_per_100m_mean"], 2)),
        cell_val(s4, "E21", int(fs["distilled_student"]["isolated_noise_sum"])),
        cell_val(s4, "A22", "全島蒸餾差異 (蒸餾後 - 未蒸餾)"),
        cell_formula(s4, "B22", "B21-B20"),
        cell_formula(s4, "C22", "C21-C20"),
        cell_formula(s4, "D22", "D21-D20"),
        cell_formula(s4, "E22", "E21-E20"),
        cell_style(s4, "B20:D22", numFmt="0.00"),
        cell_style(s4, "E20:E22", numFmt="#,##0"),
    ]

    # ── Sheet 4: 表6_圖9至10_32強震站驗證 (native ScatterChart auto-updates from I4:K35) ──
    s6 = "表6_圖9至10_32強震站驗證"
    for r, code in t6_codes.items():
        if code in summ_by_code:
            sr = summ_by_code[code]
            cmds += [
                cell_val(s6, f"H{r}", round(float(sr["vs30_voxel_ms"]), 1)),
                cell_val(s6, f"I{r}", round(float(sr["f0_obs_hz"]), 2)),
                cell_val(s6, f"J{r}", round(float(sr["f0_voxel_hz"]), 2)),
                cell_val(s6, f"K{r}", round(float(sr["f0_quarter_hz"]), 2)),
            ]
    cmds += [
        cell_val(s6, "C36", f"r = {vox['pearson_r']:.4f}"),
        cell_val(s6, "K37", "32 站動態 RMSE (Hz)"),
        cell_formula(s6, "L37", "SQRT(SUMSQ(L4:L35)/COUNT(L4:L35))"),
        cell_val(s6, "M37", f"1/4 波長 RMSE = {qwl['rmse_hz']:.3f} Hz"),
        cell_style(s6, "L37", numFmt="0.000"),
        cell_style(s6, "K37:M37", **{"font.bold": "true", "fill": "E8F4F8"}),
    ]

    # ── Sheet 5: 表7_六大盆地場址效應彙整 (native ColumnChart auto-updates from G4:J9) ──
    s7 = "表7_六大盆地場址效應彙整"
    for r, zh_name in t7_names.items():
        bk = BASIN_KEY_BY_ZH.get(zh_name)
        if bk and bk in mb:
            b = mb[bk]
            cmds += [
                cell_val(s7, f"C{r}", round(b["h_eff_m"]["mean"], 1)),
                cell_val(s7, f"D{r}", round(b["vs30_ms"]["mean"], 1)),
                cell_val(s7, f"E{r}", round(b["f0_hz"]["min"], 2)),
                cell_val(s7, f"F{r}", round(b["f0_hz"]["max"], 2)),
                cell_val(s7, f"G{r}", round(b["f0_hz"]["mean"], 2)),
                cell_val(s7, f"H{r}", round(b["period_t0_s"]["mean"], 2)),
                cell_val(s7, f"I{r}", round(b["peak_amplification"]["mean"], 2)),
                cell_val(s7, f"J{r}", round(b["peak_amplification"]["max"], 2)),
            ]

    # ── Sheet 6: 表8_圖18至19_邊緣與反應譜 (BOTH native ScatterCharts auto-update) ──
    s8 = "表8_圖18至19_邊緣與反應譜"
    t8_clay = df_t8.loc[df_t8["英文代號"] == "Clay / Mud"].iloc[0]
    t8_sand = df_t8.loc[df_t8["英文代號"] == "Alluvial Sand"].iloc[0]
    t8_grav = df_t8.loc[df_t8["英文代號"] == "Proximal Gravel"].iloc[0]
    cmds += [
        cell_val(s8, "A1", "表 8. 三大代表性沉積相之一維黏彈性傳遞函數 |H(f)|、阻尼比與盆地邊緣距離分群對照表 (修正阻尼符號)"),
        cell_val(s8, "G3", "等效阻尼比 ζ (%)"),
        cell_val(s8, "A4", "深槽軟弱黏土相 (H=55m, Qs=18)"),
        cell_val(s8, "B4", float(t8_clay["剪力波速_Vs_ms"])),
        cell_val(s8, "C4", round(float(t8_clay["基盤波阻抗比_alpha"]), 3)),
        cell_val(s8, "D4", round(float(t8_clay["共振主頻_f0_Hz"]), 2)),
        cell_val(s8, "E4", round(float(t8_clay["基本週期_T0_s"]), 2)),
        cell_val(s8, "F4", round(float(t8_clay["理論放大倍率_H_f0"]), 2)),
        cell_val(s8, "G4", round(float(t8_clay["等效阻尼比_pct"]), 2)),
        cell_val(s8, "A5", "沖積中細砂相 (H=45m, Qs=25)"),
        cell_val(s8, "B5", float(t8_sand["剪力波速_Vs_ms"])),
        cell_val(s8, "C5", round(float(t8_sand["基盤波阻抗比_alpha"]), 3)),
        cell_val(s8, "D5", round(float(t8_sand["共振主頻_f0_Hz"]), 2)),
        cell_val(s8, "E5", round(float(t8_sand["基本週期_T0_s"]), 2)),
        cell_val(s8, "F5", round(float(t8_sand["理論放大倍率_H_f0"]), 2)),
        cell_val(s8, "G5", round(float(t8_sand["等效阻尼比_pct"]), 2)),
        cell_val(s8, "A6", "山前粗礫石相 (H=35m, Qs=35)"),
        cell_val(s8, "B6", float(t8_grav["剪力波速_Vs_ms"])),
        cell_val(s8, "C6", round(float(t8_grav["基盤波阻抗比_alpha"]), 3)),
        cell_val(s8, "D6", round(float(t8_grav["共振主頻_f0_Hz"]), 2)),
        cell_val(s8, "E6", round(float(t8_grav["基本週期_T0_s"]), 2)),
        cell_val(s8, "F6", round(float(t8_grav["理論放大倍率_H_f0"]), 2)),
        cell_val(s8, "G6", round(float(t8_grav["等效阻尼比_pct"]), 2)),
        # Table 8B: true 1D viscoelastic |H(f)| curves (25 points, 0.2-6.0 Hz)
        cell_val(s8, "A10", "表 8B. 三大代表性沉積相之一維黏彈性理論傳遞函數 |H(f)| 曲線數據 (0.2–6.0 Hz，修正阻尼符號)"),
        cell_val(s8, "A11", "頻率 f (Hz)"),
        cell_val(s8, "B11", "軟弱黏土相 |H(f)|"),
        cell_val(s8, "C11", "沖積中細砂相 |H(f)|"),
        cell_val(s8, "D11", "山前粗礫石相 |H(f)|"),
    ]
    freqs_25, curves_25 = compute_three_facies_25pts()
    for i, fv in enumerate(freqs_25):
        rr = 12 + i
        cmds += [
            cell_val(s8, f"A{rr}", round(float(fv), 2)),
            cell_val(s8, f"B{rr}", round(float(curves_25["clay"][i]), 3)),
            cell_val(s8, f"C{rr}", round(float(curves_25["sand"][i]), 3)),
            cell_val(s8, f"D{rr}", round(float(curves_25["gravel"][i]), 3)),
        ]
    # Table 8C: 32 stations d_edge and fixed-damping residuals
    for r, code in t8_codes.items():
        if code in t6_by_code:
            tr = t6_by_code[code]
            de = round(float(tr["距邊界_d_edge_km"]), 2)
            res_hz = round(float(tr["主頻殘差_delta_f0_Hz"]), 2)
            grp_lbl = "近邊緣 (<6 km)" if de < 6.0 else "平原中心 (>=6 km)"
            cmds += [
                cell_val(s8, f"I{r}", de),
                cell_val(s8, f"J{r}", res_hz),
                cell_val(s8, f"K{r}", grp_lbl),
            ]

    # ── Sheet 7: 表9_圖20至21_Z1.0與相關性 ──
    s9 = "表9_圖20至21_Z1.0與相關性"
    cmds += [
        cell_val(s9, "A1", "表 9. 全臺 32 座 EGDT 強震站 Z1.0、H_sed 與淺層 Vs30 對實測共振週期 T0 之相關性比較表 (雙因子共同控制)"),
        cell_val(s9, "A4", "深部基盤深度 Z1.0 (Vs=1.0 km/s) vs. 實測週期 T0"),
        cell_val(s9, "C4", round(float(rz1), 4)),
        cell_val(s9, "D4", round(float(rhoz1), 4)),
        cell_val(s9, "E4", round(float(rz1 ** 2), 4)),
        cell_val(s9, "F4", float(f"{pz1:.2e}")),
        cell_val(s9, "A5", "沉積層總厚度 H_sed (聲學基盤深度) vs. 實測週期 T0"),
        cell_val(s9, "C5", round(float(rhs), 4)),
        cell_val(s9, "D5", round(float(rhohs), 4)),
        cell_val(s9, "E5", round(float(rhs ** 2), 4)),
        cell_val(s9, "F5", float(f"{phs:.2e}")),
        cell_val(s9, "A6", "3D像素模型正演主頻 f0,3D vs. 實測主頻 f0,obs"),
        cell_val(s9, "C6", round(float(rf0), 4)),
        cell_val(s9, "D6", round(float(rhof0), 4)),
        cell_val(s9, "E6", round(float(vox["r2"]), 4)),
        cell_val(s9, "F6", float(f"{pf0:.2e}")),
        cell_val(s9, "A7", "實測淺層剪力波速 Vs30 vs. 實測週期 T0"),
        cell_val(s9, "C7", round(float(rvs), 4)),
        cell_val(s9, "D7", round(float(rhovs), 4)),
        cell_val(s9, "E7", round(float(rvs ** 2), 4)),
        cell_val(s9, "F7", float(f"{pvs:.2e}")),
        cell_val(s9, "K3", "實測 Vs30 (m/s)"),
        cell_style(s9, "K3", **{"font.bold": "true", "font.color": "FFFFFF", "fill": "2E75B6", "alignment.horizontal": "center"}),
    ]
    for r, code in t9_codes.items():
        if code in summ_by_code:
            cmds.append(cell_val(s9, f"K{r}", round(float(summ_by_code[code]["vs30_obs_ms"]), 1)))

    # Write & execute atomic officecli batch
    BATCH_JSON.write_text(json.dumps(cmds, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[3/5] Applying {len(cmds)} cell/formula updates via atomic officecli batch...")
    res_b = run_cli("batch", str(DST_XLSX), "--input", str(BATCH_JSON), "--json")
    print("  Batch result:", res_b.stdout.strip()[:260])

    # Update native Excel chart titles & axis titles + replace embedded PNGs with clean 300 DPI versions
    print("[4/5] Updating native Excel chart titles and replacing embedded PNGs with clean 300 DPI figures...")
    chart_updates = [
        ("/表4_圖5_電測蒸餾與少數類/chart[1]", {"title": "384 口井 5-Fold 零洩漏電測知識蒸餾指標比較圖（無資料洩漏）"}),
        ("/表6_圖9至10_32強震站驗證/chart[1]", {"title": f"32 座真實 EGDT 測站 3D像素正演主頻 vs. 1/4 波長法 (r={vox['pearson_r']:.4f}, RMSE={vox['rmse_hz']:.3f} Hz)"}),
        ("/表7_六大盆地場址效應彙整/chart[1]", {"title": "臺灣六大沉積盆地 5,580 柱 3D像素場址效應統計（修正阻尼符號）"}),
        ("/表8_圖18至19_邊緣與反應譜/chart[1]", {"title": "32 座真實 EGDT 測站距盆地邊界距離 d_edge 與主頻殘差迴歸圖"}),
        ("/表8_圖18至19_邊緣與反應譜/chart[2]", {"title": "三大代表性沉積相之一維黏彈性理論傳遞函數 |H(f)|（修正阻尼符號）", "axistitle": "理論放大倍率 |H(f)| (倍)"}),
        ("/表9_圖20至21_Z1.0與相關性/chart[1]", {"title": f"32 座 EGDT 測站深部基盤 Z1.0 vs. 實測共振週期 T0 (r={rz1:+.4f}, R²={rz1**2:.4f})"}),
    ]
    for path, props in chart_updates:
        args = ["set", str(DST_XLSX), path]
        for k, v in props.items():
            args += ["--prop", f"{k}={v}"]
        run_cli(*args)

    # Replace embedded PNGs via remove + add at exact original cell-anchor coordinates
    # (Remember: remove shifts indices down, so always remove in reverse index order per sheet!)
    img_replacements = [
        ("圖7_圖8_盆地構造與水動力", 1, 3, 30, 12, 22, MAPS_DIR / "fig08_chianan_3d_profile.png"),
        ("表6_圖9至10_32強震站驗證", 1, 7, 41, 9, 24, CHARTS_DIR / "fig09_station_transfer_spectra_fixed.png"),
        ("表7_六大盆地場址效應彙整", 6, 8, 51, 7, 15, MAPS_DIR / "fig17_basin_map_yilan.png"),
        ("表7_六大盆地場址效應彙整", 5, 4, 51, 4, 15, MAPS_DIR / "fig16_basin_map_pingtung.png"),
        ("表7_六大盆地場址效應彙整", 4, 0, 51, 4, 15, MAPS_DIR / "fig15_basin_map_taichung.png"),
        ("表7_六大盆地場址效應彙整", 3, 8, 35, 7, 15, MAPS_DIR / "fig14_basin_map_taipei.png"),
        ("表7_六大盆地場址效應彙整", 2, 4, 35, 4, 15, MAPS_DIR / "fig13_basin_map_zhuoshui.png"),
        ("表7_六大盆地場址效應彙整", 1, 0, 35, 4, 15, MAPS_DIR / "fig12_basin_map_chianan.png"),
        ("表9_圖20至21_Z1.0與相關性", 1, 0, 47, 8, 21, CHARTS_DIR / "fig20_z10_and_vs30_vs_t0.png"),
    ]
    for sh, pic_idx, x, y, w, h, img_p in img_replacements:
        assert img_p.exists(), f"Missing image: {img_p}"
        run_cli("remove", str(DST_XLSX), f"/{sh}/picture[{pic_idx}]")
    for sh, _pic_idx, x, y, w, h, img_p in reversed(img_replacements):
        run_cli(
            "add", str(DST_XLSX), f"/{sh}",
            "--type", "image",
            "--prop", f"src={img_p}",
            "--prop", f"x={x}",
            "--prop", f"y={y}",
            "--prop", f"width={w}",
            "--prop", f"height={h}",
        )

    # Widen columns where updated labels/numbers were inserted
    col_widths = [
        (s0, "C", 56), (s0, "E", 44),
        (s3, "A", 42),
        (s4, "A", 42),
        (s6, "C", 18), (s6, "K", 20), (s6, "M", 22),
        (s8, "A", 36), (s8, "G", 20), (s8, "K", 18),
        (s9, "A", 46), (s9, "K", 16),
    ]
    for sh, cl, wd in col_widths:
        run_cli("set", str(DST_XLSX), f"/{sh}/col[{cl}]", "--prop", f"width={wd}", check=False)

    # Flush and close resident
    run_cli("close", str(DST_XLSX))

    # Validate OpenXML schema
    print("[5/5] Validating updated Excel workbook via officecli validate & refreshing MANIFEST.json...")
    res_v = run_cli("validate", str(DST_XLSX))
    print("  Validate:", res_v.stdout.strip())
    refresh_manifest()
    if BATCH_JSON.exists():
        BATCH_JSON.unlink()
    print("DONE! Updated Excel workbook saved at:", DST_XLSX)


if __name__ == "__main__":
    main()
