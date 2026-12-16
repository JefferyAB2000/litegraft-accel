# Paper and slide figures

Every figure comes as PNG (for slides) and SVG (editable, for the paper). Numbers are from the
v3.3.4 csynth (`syn_report-20261215T214825-ff2e`).

| Folder | Figures |
|---|---|
| `1_diagrams_clean_style/` | **Preferred final style** (navy banner, pastel rounded boxes): `arch_clean` (whole accelerator), `dw_pw_engine` (fused DW/PW engine with real channel widths and a per-block Cin->Cout table), `gru_clean` (ConvGRU on the engine), `sampling_clean` (correlation lookup), `corr_build_clean` (on-the-fly pyramid build) |
| `2_diagrams_paper_style/` | IEEE-style flat versions: architecture, correlation sampling (simple and `_detailed`), correlation build |
| `3_charts_utilization_EPE/` | Utilisation by module (`_plot` = chart only), utilisation table (PNG/SVG + `.csv` with DSP/LUT/FF/BRAM per sub-module), EPE per iteration FP32 vs INT8 |
| `4_v3.2_diagrams/` | Earlier v3.2 top-level and engine diagrams |
| `5_source_scripts/` | Python scripts that draw every figure (`fig_*.py`, helpers `cleankit.py`, `paperkit.py`, `svgkit.py`; needs `cairosvg`) and `LiteGRAFT_v334_figures.ipynb` (Colab notebook for the charts, all data inline) |

To regenerate: `python3 5_source_scripts/fig_arch_clean.py` (and so on). Edit numbers in the
notebook or `fig_v334_slides.py` for the charts.
