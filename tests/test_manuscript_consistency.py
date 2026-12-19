"""Strict automated consistency and integrity tests for the clean TISF poster bundle."""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = ROOT.parent / "tisf_clean_poster_bundle"
CLEAN_DATA_DIR = BUNDLE_ROOT / "01_clean_data"
CHARTS_DIR = BUNDLE_ROOT / "02_poster_charts_300dpi"
MAPS_DIR = BUNDLE_ROOT / "03_basin_maps_300dpi"
TABLES_DIR = BUNDLE_ROOT / "04_clean_tables_and_excel"
META_DIR = BUNDLE_ROOT / "05_poster_summary_and_manifest"

EGDT_CSV_PATH = ROOT / "data" / "raw" / "seismic" / "tsmip_egdt_site_truth.csv"
SITE_TRUTH_CSV_PATH = ROOT / "data" / "raw" / "seismic" / "tsmip_site_truth.csv"
POSTER_MD_PATH = META_DIR / "POSTER_DATA_SHEET.md"
MANIFEST_PATH = META_DIR / "MANIFEST.json"
EXCEL_PATH = TABLES_DIR / "TISF_Clean_Data_and_Tables.xlsx"

FORBIDDEN_LEGACY_STRINGS = [
    "0.9960",
    "0.9037",
    "0.562",
    "44.85",
    "0.9288",
    "CHY046",
    "8.81",
    "46.84",
    "體素",
]


def test_egdt_site_truth_provenance():
    """Verify all 32 EGDT strong-motion stations have verified provenance and clean schema."""
    for path in (EGDT_CSV_PATH, SITE_TRUTH_CSV_PATH, CLEAN_DATA_DIR / "tsmip_egdt_site_truth.csv"):
        assert path.exists(), f"Missing {path}"
        df = pd.read_csv(path)
        assert len(df) == 32, f"Expected 32 stations in {path.name}, got {len(df)}"
        assert "earthquake_event" not in df.columns
        assert "source_verified" in df.columns
        assert "source_ref" in df.columns
        assert (df["source_verified"] == "yes").all()
        assert df["source_ref"].notna().all() and (df["source_ref"].str.len() > 10).all()
        assert "CHY046" not in df["station_code"].values


def test_clean_poster_bundle_no_hallucinations_or_old_terms():
    """Ensure zero legacy hallucinated numbers or deprecated terms appear in POSTER_DATA_SHEET.md or CSVs."""
    poster_text = POSTER_MD_PATH.read_text(encoding="utf-8")
    for bad in FORBIDDEN_LEGACY_STRINGS:
        assert bad not in poster_text, f"Forbidden string {bad!r} found in POSTER_DATA_SHEET.md"

    csv_files = sorted(TABLES_DIR.glob("*.csv"))
    assert len(csv_files) == 6, f"Expected 6 clean CSV tables, found {len(csv_files)}"
    for csv_path in csv_files:
        text = csv_path.read_text(encoding="utf-8-sig")
        for bad in FORBIDDEN_LEGACY_STRINGS:
            assert bad not in text, f"Forbidden string {bad!r} found in {csv_path.name}"


def test_clean_poster_bundle_exact_metrics():
    """Strictly verify POSTER_DATA_SHEET.md and CSV tables match 01_clean_data/ JSONs with zero fallback `or` logic."""
    poster_text = POSTER_MD_PATH.read_text(encoding="utf-8")

    school = json.loads((CLEAN_DATA_DIR / "school_borehole_integration_metrics.json").read_text(encoding="utf-8"))
    dist = json.loads((CLEAN_DATA_DIR / "distillation_benchmark_metrics.json").read_text(encoding="utf-8"))
    tsmip = json.loads((CLEAN_DATA_DIR / "tsmip_closed_loop_metrics.json").read_text(encoding="utf-8"))
    sens = json.loads((CLEAN_DATA_DIR / "margin_stiffness_sensitivity.json").read_text(encoding="utf-8"))
    deep = json.loads((CLEAN_DATA_DIR / "seismic_site_effects_deep_metrics.json").read_text(encoding="utf-8"))
    mb = json.loads((CLEAN_DATA_DIR / "taiwan_all_basins_microzonation_metrics.json").read_text(encoding="utf-8"))

    # Exact metrics in POSTER_DATA_SHEET.md
    comb = school["5fold_groupkfold_combined"]
    sp = school["spatial_block_cv"]
    assert f"{comb['rf_raw']['acc_l2_mean']:.2f}%" in poster_text
    assert f"{comb['rf_phys']['acc_l2_mean']:.2f}%" in poster_text
    assert f"{comb['seqnet']['acc_l2_mean']:.2f}%" in poster_text
    assert f"{comb['seqnet']['macro_f1_mean'] * 100:.2f}%" in poster_text
    assert f"{sp['baseline_rf']['acc_l2_mean']:.2f}%" in poster_text
    assert f"{sp['combined_rf']['acc_l2_mean']:.2f}%" in poster_text
    assert f"{sp['baseline_seqnet']['acc_l2_mean']:.2f}%" in poster_text
    assert f"{sp['combined_seqnet']['acc_l2_mean']:.2f}%" in poster_text

    assert dist["leakage_free_verified"] is True
    assert dist["n_folds"] == 5
    p_sum = dist["5fold_petro_wells_summary"]
    f_sum = dist["5fold_full_island_summary"]
    assert f"{p_sum['baseline_student']['acc_l2_mean']:.2f}%" in poster_text
    assert f"{p_sum['teacher_17d']['acc_l2_mean']:.2f}%" in poster_text
    assert f"{p_sum['distilled_student']['acc_l2_mean']:.2f}%" in poster_text
    assert f"{f_sum['baseline_student']['acc_l2_mean']:.2f}%" in poster_text
    assert f"{f_sum['distilled_student']['acc_l2_mean']:.2f}%" in poster_text

    assert f"{tsmip['f0_voxel_vs_obs']['pearson_r']:.4f}" in poster_text
    assert f"{tsmip['f0_voxel_vs_obs']['r2']:.4f}" in poster_text
    assert f"{tsmip['f0_voxel_vs_obs']['rmse_hz']:.3f} Hz" in poster_text
    assert f"{tsmip['quarter_wavelength_vs_obs']['rmse_hz']:.3f} Hz" in poster_text
    assert f"{sens['rmse_hz']:.3f} Hz" in poster_text
    assert f"{sens['r2']:.4f}" in poster_text

    edge = deep["basin_edge_effect"]
    assert f"{edge['linear_regression']['r']:.4f}" in poster_text
    assert f"{edge['linear_regression']['r2']:.4f}" in poster_text
    assert f"{edge['linear_regression']['p_value']:.4f}" in poster_text
    assert f"{edge['near_edge_stations_d_lt_6km']['mean_bias_hz']:+.3f} Hz" in poster_text
    assert f"{edge['basin_center_stations_d_ge_6km']['mean_bias_hz']:+.3f} Hz" in poster_text

    assert f"{mb['chianan']['peak_amplification']['max']:.3f}" in poster_text
    assert f"{mb['taichung']['peak_amplification']['max']:.3f}" in poster_text

    # Cross-check Table 06 and Table 07 CSVs directly
    df_t6 = pd.read_csv(TABLES_DIR / "table06_egdt_32_stations_verified.csv")
    assert len(df_t6) == 32
    assert "CHY046" not in df_t6["測站代碼"].values
    assert df_t6.loc[df_t6["測站代碼"] == "CHY024", "所屬盆地"].iloc[0] == "Zhuoshui"
    assert df_t6["修正後放大倍率_A_max"].max() < 10.0

    df_t7 = pd.read_csv(TABLES_DIR / "table07_six_basins_5580_columns_fixed.csv")
    assert len(df_t7) == 6
    assert int(df_t7["有效3D像素柱數"].sum()) == 5580
    assert df_t7["最大放大倍率_A_max"].max() < 6.0

    df_t8 = pd.read_csv(TABLES_DIR / "table08_three_facies_transfer_functions.csv")
    assert len(df_t8) == 3
    assert df_t8["理論放大倍率_H_f0"].max() < 10.0


def test_clean_excel_has_real_formulas():
    """Verify TISF_Clean_Data_and_Tables.xlsx uses real dynamic Excel formulas and contains zero legacy strings."""
    assert EXCEL_PATH.exists(), f"Missing {EXCEL_PATH}"
    ns_main = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    expected_sheets = {
        "Overview",
        "Table03_Classification_CV",
        "Table05_Distillation_5Fold",
        "Table06_EGDT_32Stations",
        "Table07_SixBasins_5580",
        "Table08_ThreeFacies_TF",
        "Table09_T0_Correlations",
    }

    formulas = []
    with zipfile.ZipFile(EXCEL_PATH) as z:
        wb_xml = ET.fromstring(z.read("xl/workbook.xml"))
        sheet_names = {s.attrib["name"] for s in wb_xml.findall(".//m:sheet", ns_main)}
        assert expected_sheets.issubset(sheet_names), f"Missing sheets: {expected_sheets - sheet_names}"

        # Shared strings (if any)
        if "xl/sharedStrings.xml" in z.namelist():
            sst = z.read("xl/sharedStrings.xml").decode("utf-8", errors="ignore")
            for bad in FORBIDDEN_LEGACY_STRINGS:
                assert bad not in sst, f"Forbidden string {bad!r} found in Excel sharedStrings"

        for name in sorted(z.namelist()):
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"):
                xml_text = z.read(name).decode("utf-8", errors="ignore")
                root = ET.fromstring(xml_text)
                for f_el in root.findall(".//m:f", ns_main):
                    if f_el.text:
                        formulas.append(f_el.text)
                for t_el in root.findall(".//m:t", ns_main):
                    if t_el.text:
                        for bad in FORBIDDEN_LEGACY_STRINGS:
                            assert bad not in t_el.text, f"Forbidden string {bad!r} found in {name}: {t_el.text!r}"
                for v_el in root.findall(".//m:v", ns_main):
                    if v_el.text:
                        raw_v = v_el.text.strip()
                        for bad in FORBIDDEN_LEGACY_STRINGS:
                            # Compare numeric strings by IEEE-754 value so 0.563 (0.5629999999999999) isn't a false positive
                            if re.fullmatch(r"-?\d+\.\d+", bad) and re.fullmatch(r"-?\d+(\.\d+)?", raw_v):
                                assert abs(float(raw_v) - float(bad)) > 1e-6, (
                                    f"Forbidden numeric {bad!r} found in {name}: {raw_v!r}"
                                )
                            else:
                                assert bad not in raw_v, f"Forbidden string {bad!r} found in {name}: {raw_v!r}"

    assert any(f.startswith("AVERAGE(") for f in formulas), "Excel missing AVERAGE() formulas"
    assert any(f.startswith("SUM(") for f in formulas), "Excel missing SUM() formulas"
    assert any("SQRT(SUMSQ(" in f for f in formulas), "Excel missing dynamic RMSE SQRT(SUMSQ(...)) formula"


def test_clean_bundle_manifest_and_charts():
    """Verify all expected 300 DPI charts/maps exist and every MANIFEST.json SHA-256 hash matches disk."""
    expected_charts = [
        "fig04_ablation_and_15km_spatial_cv.png",
        "fig06_zero_leakage_distillation_5fold.png",
        "fig07_zhuoshui_grain_decay.png",
        "fig09_station_transfer_spectra_fixed.png",
        "fig10_tsmip_32stations_regression.png",
        "fig11_six_basins_summary_fixed.png",
        "fig18_basin_edge_error_analysis.png",
        "fig19_three_facies_transfer_functions.png",
        "fig20_z10_and_vs30_vs_t0.png",
    ]
    for fn in expected_charts:
        p = CHARTS_DIR / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or empty chart: {p}"

    expected_maps = [
        "fig08_chianan_3d_profile.png",
        "fig12_basin_map_chianan.png",
        "fig13_basin_map_zhuoshui.png",
        "fig14_basin_map_taipei.png",
        "fig15_basin_map_taichung.png",
        "fig16_basin_map_pingtung.png",
        "fig17_basin_map_yilan.png",
    ]
    for fn in expected_maps:
        p = MAPS_DIR / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or empty map: {p}"

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["git_branch"] == "fix/audit-clean-rerun"
    assert len(manifest["files"]) == manifest["file_count"]
    for entry in manifest["files"]:
        fp = BUNDLE_ROOT / entry["relative_path"]
        assert fp.exists(), f"Manifest file missing on disk: {fp}"
        assert fp.stat().st_size == entry["size_bytes"], f"Size mismatch for {entry['relative_path']}"
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == entry["sha256"], f"SHA-256 mismatch for {entry['relative_path']}"
