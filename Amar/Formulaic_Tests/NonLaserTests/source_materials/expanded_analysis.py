"""Additional analyses for the expanded biochar optimization/control manuscript.

All raw values in the two CSV files are source transcriptions, not synthetic
observations. Derived quantities are labelled in output names and the paper.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def relative_change(a: float, b: float) -> float:
    return (b - a) / a * 100.0


def run() -> dict:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    vine = pd.read_csv(DATA / "garzon_camacho_2026_vineyard_summary.csv")
    if len(vine) != 2 or set(vine["sample"]) != {"BVT300", "BVT600"}:
        raise ValueError("Expected the two published vineyard treatments")
    # Derived mass yields: response means multiplied by composition means.
    # These are estimates from treatment means, not means of replicate-level products.
    vine["fixed_carbon_mass_yield_from_means_wt_pct_feed"] = (
        vine.yield_mean_wt_pct * vine.fixed_carbon_mean_wt_pct / 100.0
    )
    vine["elemental_carbon_mass_yield_from_means_wt_pct_feed"] = (
        vine.yield_mean_wt_pct * vine.total_carbon_mean_wt_pct / 100.0
    )
    vine.to_csv(RESULTS / "vineyard_derived_metrics.csv", index=False)
    lo = vine.loc[vine["sample"] == "BVT300"].iloc[0]
    hi = vine.loc[vine["sample"] == "BVT600"].iloc[0]
    metrics = [
        ("biochar yield", lo.yield_mean_wt_pct, hi.yield_mean_wt_pct, "wt% biochar/dry feed"),
        ("fixed carbon in biochar", lo.fixed_carbon_mean_wt_pct, hi.fixed_carbon_mean_wt_pct, "wt% of biochar"),
        ("fixed-carbon mass yield from treatment means", lo.fixed_carbon_mass_yield_from_means_wt_pct_feed, hi.fixed_carbon_mass_yield_from_means_wt_pct_feed, "wt% of dry feedstock"),
        ("elemental carbon mass yield from treatment means", lo.elemental_carbon_mass_yield_from_means_wt_pct_feed, hi.elemental_carbon_mass_yield_from_means_wt_pct_feed, "wt% of dry feedstock"),
        ("volatile matter", lo.volatile_matter_mean_wt_pct, hi.volatile_matter_mean_wt_pct, "wt% of biochar"),
        ("ash", lo.ash_mean_wt_pct, hi.ash_mean_wt_pct, "wt% of biochar"),
        ("total carbon", lo.total_carbon_mean_wt_pct, hi.total_carbon_mean_wt_pct, "wt% of biochar"),
        ("pH", lo.pH_mean, hi.pH_mean, "pH units"),
        ("electrical conductivity", lo.EC_mean_uS_cm, hi.EC_mean_uS_cm, "microS/cm"),
        ("H/C atomic ratio", lo.H_C_atomic, hi.H_C_atomic, "molar ratio"),
        ("O/C atomic ratio", lo.O_C_atomic, hi.O_C_atomic, "molar ratio"),
    ]
    delta = pd.DataFrame([{"metric": n, "BVT300": a, "BVT600": b, "unit": u,
                           "absolute_change_BVT600_minus_BVT300": b-a,
                           "relative_change_pct": relative_change(a,b)}
                          for n,a,b,u in metrics])
    delta.to_csv(RESULTS / "vineyard_temperature_contrasts.csv", index=False)

    ind = pd.read_csv(DATA / "meyer_2025_industrial_products.csv")
    wood = ind.loc[ind["product"] == "Wood-residue biochar"].iloc[0]
    re = ind.loc[ind["product"] == "Rock-enhanced biochar"].iloc[0]
    cols = ["ash_dry_wt_pct","total_carbon_dry_wt_pct","organic_carbon_dry_wt_pct",
            "H_C_molar","O_C_molar","pH_CaCl2","bulk_density_kg_m3",
            "water_holding_capacity_pct","salt_g_kg","arsenic_mg_kg","lead_mg_kg",
            "nickel_mg_kg","chromium_mg_kg","total_16_EPA_PAH_mg_kg"]
    comp=[]
    for c in cols:
        a,b=float(wood[c]),float(re[c])
        comp.append({"property":c,"wood_residue_biochar":a,"rock_enhanced_biochar":b,
                     "difference_RE_minus_wood":b-a,
                     "relative_change_pct":relative_change(a,b) if a != 0 else np.nan})
    comp=pd.DataFrame(comp)
    comp.to_csv(RESULTS / "industrial_product_contrasts.csv", index=False)

    # Published scenario-aware life-cycle model summaries. These are literature
    # model outputs, not new simulations and not measured pyrolysis-plant data.
    cdr = pd.read_csv(DATA / "kane_2025_cdr_scenarios.csv")
    if set(cdr["scenario"]) != {"Best-practice", "Poor-practice"}:
        raise ValueError("Expected best-practice and poor-practice LCA scenarios")
    cdr.to_csv(RESULTS / "published_cdr_scenario_summary.csv", index=False)

    summary = {
        "vineyard_n_per_treatment": 3,
        "vineyard_yield_drop_percentage_points": float(hi.yield_mean_wt_pct-lo.yield_mean_wt_pct),
        "vineyard_yield_relative_change_pct": relative_change(lo.yield_mean_wt_pct,hi.yield_mean_wt_pct),
        "vineyard_fixed_carbon_concentration_change_pp": float(hi.fixed_carbon_mean_wt_pct-lo.fixed_carbon_mean_wt_pct),
        "vineyard_fixed_carbon_mass_yield_BVT300": float(lo.fixed_carbon_mass_yield_from_means_wt_pct_feed),
        "vineyard_fixed_carbon_mass_yield_BVT600": float(hi.fixed_carbon_mass_yield_from_means_wt_pct_feed),
        "vineyard_elemental_carbon_mass_yield_BVT300": float(lo.elemental_carbon_mass_yield_from_means_wt_pct_feed),
        "vineyard_elemental_carbon_mass_yield_BVT600": float(hi.elemental_carbon_mass_yield_from_means_wt_pct_feed),
        "vineyard_HC_relative_change_pct": relative_change(lo.H_C_atomic,hi.H_C_atomic),
        "vineyard_OC_relative_change_pct": relative_change(lo.O_C_atomic,hi.O_C_atomic),
        "vineyard_EC_relative_change_pct": relative_change(lo.EC_mean_uS_cm,hi.EC_mean_uS_cm),
        "industrial_ash_difference_pp": float(re.ash_dry_wt_pct-wood.ash_dry_wt_pct),
        "industrial_total_carbon_relative_change_pct": relative_change(wood.total_carbon_dry_wt_pct,re.total_carbon_dry_wt_pct),
        "industrial_WH_capacity_relative_change_pct": relative_change(wood.water_holding_capacity_pct,re.water_holding_capacity_pct),
        "industrial_bulk_density_relative_change_pct": relative_change(wood.bulk_density_kg_m3,re.bulk_density_kg_m3),
        "cdr_best_practice_median_net_removal_kgCO2e_per_kg_biomass": float(cdr.loc[cdr.scenario == "Best-practice", "median_net_CDR_kgCO2e_per_kg_biomass"].iloc[0]),
        "cdr_poor_practice_median_net_emissions_kgCO2e_per_kg_biomass": float(-cdr.loc[cdr.scenario == "Poor-practice", "median_net_CDR_kgCO2e_per_kg_biomass"].iloc[0]),
        "cdr_poor_practice_probability_net_emissions_pct": float(cdr.loc[cdr.scenario == "Poor-practice", "probability_net_emissions_pct"].iloc[0]),
        "note": "Derived from published treatment means, industrial product characterization and published LCA scenario medians; no time-series controller observations."
    }
    (RESULTS/"expanded_analysis_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")

    # Figure: two treatment conditions and quality trade-off. The marker sizes
    # are fixed because the underlying independent replicate values are unavailable.
    fig, ax = plt.subplots(figsize=(7.2,4.8))
    ax.errorbar(vine.temperature_C, vine.yield_mean_wt_pct,
                yerr=vine.yield_sd_wt_pct, fmt='o-', capsize=4,
                label='Biochar yield (mean ± SD)')
    ax.set_xlabel('Pyrolysis temperature (°C)')
    ax.set_ylabel('Biochar yield (wt% of dry feedstock)')
    ax2=ax.twinx()
    ax2.errorbar(vine.temperature_C, vine.fixed_carbon_mean_wt_pct,
                 yerr=vine.fixed_carbon_sd_wt_pct, fmt='s--', capsize=4,
                 label='Fixed carbon (mean ± SD)')
    ax2.set_ylabel('Fixed carbon (wt% of biochar)')
    ax.set_title('Vineyard-pruning biochar: yield–composition trade-off')
    h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
    ax.legend(h1+h2,l1+l2,loc='center right',fontsize=8)
    ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(FIGURES/'fig8_vineyard_tradeoff.png',dpi=220); plt.close(fig)

    fig, axes=plt.subplots(1,2,figsize=(9.2,4.2))
    labels=['Wood-residue','Rock-enhanced']
    axes[0].bar(labels,[wood.ash_dry_wt_pct,re.ash_dry_wt_pct],label='Ash')
    axes[0].set_ylabel('Ash (wt%, dry basis)'); axes[0].set_title('Mineral fraction')
    axes[1].bar(labels,[wood.total_carbon_dry_wt_pct,re.total_carbon_dry_wt_pct],label='Total carbon')
    axes[1].set_ylabel('Total carbon (wt%, dry basis)'); axes[1].set_title('Carbon concentration')
    for ax in axes:
        ax.tick_params(axis='x',rotation=12); ax.grid(axis='y',alpha=.25)
    fig.suptitle('Industrial 650 °C products: mineral amendment changes composition')
    fig.tight_layout(); fig.savefig(FIGURES/'fig9_industrial_product_comparison.png',dpi=220); plt.close(fig)

    # Published Monte Carlo LCA scenario medians; positive = net removal,
    # negative = net emissions. This is not a controller simulation.
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    vals = cdr["median_net_CDR_kgCO2e_per_kg_biomass"].to_numpy(dtype=float)
    bars = ax.bar(cdr["scenario"], vals)
    ax.axhline(0, linewidth=0.9)
    ax.set_ylabel("Median net CO$_2$e removal (kg per kg biomass)")
    ax.set_title("Published life-cycle scenarios: process energy changes net carbon outcome")
    ax.grid(axis="y", alpha=.25)
    for bar, val in zip(bars, vals):
        label = f"{val:.2f}" if val < 0 else f"{val:.1f}"
        ax.text(bar.get_x()+bar.get_width()/2, val + (0.04 if val >= 0 else -0.08), label,
                ha="center", va="bottom" if val >= 0 else "top")
    fig.tight_layout(); fig.savefig(FIGURES/'fig10_cdr_scenario_comparison.png',dpi=220); plt.close(fig)

    # Literature evidence matrix, not pooled with the simulated controller benchmark.
    control_evidence = pd.DataFrame([
      {"study":"Bu et al. (2021)","process":"Microwave biomass pyrolysis / TGA model compounds","strategy":"Fuzzy PID vs PID","reported_metric":"Response time","reported_comparison":"38 s to 4 s","transferability":"Direct thermal-pyrolysis control precedent; microwave-TGA and model-compound conditions, not conventional biochar reactor validation."},
      {"study":"Hafting et al. (2023)","process":"Plastic-waste pyrolysis","strategy":"Open-source ZN-PI vs commercial control","reported_metric":"Temperature deviation / mean absolute error","reported_comparison":"±3 °C vs ±1–2 °C; 0.49% vs 0.14% average absolute error","transferability":"Real reactor monitoring/control evidence, but feed was mixed plastics/wax; not biomass biochar."},
      {"study":"Zlatkovikj et al. (2022)","process":"Biomass bubbling fluidized-bed boiler","strategy":"Feed-forward MPC vs PI / FF-PI / MPC","reported_metric":"Thermal-load, steam and bed-temperature fluctuation; model validated with plant data","reported_comparison":"FF-MPC lowest output fluctuation across reported scenarios","transferability":"Biomass plant control evidence, but combustion/boiler rather than pyrolysis."},
      {"study":"Faridi et al. (2024)","process":"Fluidized-bed biomass gasification","strategy":"Model-based deep RL vs MPC","reported_metric":"Syngas composition and flow regulation","reported_comparison":">15% better for composition and flow; similar syngas-temperature effectiveness","transferability":"Biomass thermochemical conversion; supervisory control concept, but gasification not biochar pyrolysis."},
      {"study":"Paudel et al. (2025)","process":"Microwave-assisted pyrolysis of agroforestry residues; 92 experiments","strategy":"Constant power ± alarm, fixed temperature, controlled heating rate","reported_metric":"Absolute yield, reproducibility, HHV, fixed carbon and energy efficiency","reported_comparison":"Absolute yield up to 33.85%; controlled ramp yielded HHV >30 MJ/kg and fixed carbon >70%; energy efficiency up to 54.1%","transferability":"Direct biomass pyrolysis mode comparison, but microwave-specific and not a PID-vs-MPC trial on a conventional reactor."},
      {"study":"Kane et al. (2025)","process":"Biochar production scenario-aware LCA","strategy":"Best-practice vs poor-practice process scenarios","reported_metric":"Net cradle-to-gate carbon removal and energy balance","reported_comparison":"Median +1.4 vs -0.09 kg CO2e/kg biomass; poor-practice net-emission probability 66%","transferability":"Monte Carlo LCA model results, not experiments or controller trials; informs energy-aware supervisory objectives."},
    ])
    control_evidence.to_csv(RESULTS/'published_control_evidence_matrix.csv',index=False)
    return summary

if __name__ == '__main__':
    print(json.dumps(run(),indent=2))
