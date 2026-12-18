"""Ambient gas / dissolved ion speciation scenarios, independent of atomistic dynamics."""

import argparse
import hashlib
import itertools
import json
import math
from importlib import resources
from pathlib import Path

from phreeqc import Phreeqc

from parcel import atmosphere

# Major cations from USGS example 1, mg per kg of solution. Convert to
# mmol/kg water for a nominal 35 g/kg salinity before applying dilution.
CATIONS = {
    "Na": 10768 / 22.98977 / 0.965,
    "K": 399.1 / 39.0983 / 0.965,
    "Mg": 1291.8 / 24.305 / 0.965,
    "Ca": 412.3 / 40.078 / 0.965,
}
DATABASE = "phreeqc.dat"


def calculate(dilution, excess, phosphorus, gas):
    # Charge is solved for pH. Independent valence inventories avoid assuming
    # equilibration of Fe(II) or sulfide with atmospheric oxidants.
    ions = {s: x * dilution for s, x in CATIONS.items()}
    ions.update({"Fe(2)": 0.1, "S(-2)": 0.0001, "P": phosphorus})
    ions["Cl"] = ions["Na"] + ions["K"] + 2 * (ions["Ca"] + ions["Mg"] + ions["Fe(2)"]) - excess
    if min(ions.values()) <= 0:
        raise ValueError("Invalid solution. Check dilution and excess cation charge.")
    pco2 = gas["pressure_bar"] * gas["mole_fractions"]["CO2"]
    log_atm = math.log10(pco2 / 1.01325)
    inputs = "\n".join(f"    {k} {v:.16g}" for k, v in ions.items())
    deck = f"""SOLUTION 1
    temp {gas["temperature_K"] - 273.15:.10f}
    pH 6 charge
    pe -4
    units mmol/kgw
{inputs}
    C(4) 1 CO2(g) {log_atm}
    Si 1 SiO2(a) 0
SELECTED_OUTPUT
    -reset false
    -high_precision true
    -pH true
    -ionic_strength true
    -percent_error true
    -charge_balance true
    -totals C(4) P S(-2) Si Fe(2) Cl Ca Mg Na K
    -molalities CO2 HCO3- CO3-2 H2PO4- HPO4-2 Fe+2 HS- H2S
    -saturation_indices Calcite Siderite Mackinawite Vivianite Hydroxyapatite SiO2(a) CO2(g)
    -user_punch true
USER_PUNCH
    -headings CO2_atm CO2_phi
    10 PUNCH PR_P("CO2(g)"),PR_PHI("CO2(g)")
END
"""
    ph = Phreeqc()
    ph.SetSelectedOutputFileOn(False)
    if ph.LoadBuiltInDatabase(DATABASE) or ph.RunString(deck) or ph.GetWarningString():
        raise ArithmeticError(ph.GetErrorString() + ph.GetWarningString())
    data = {k: v[0] for k, v in ph.GetSelectedOutput().items()}
    errors = [abs(data[f"{k}(mol/kgw)"] * 1000 / v - 1) for k, v in ions.items()]
    if (
        not all(math.isfinite(x) for x in data.values())
        or max(errors) > 1.0e-7
        or abs(data["charge(eq)"]) > 1.0e-8
        or abs(data["si_SiO2(a)"]) > 1.0e-7
        or abs(data["CO2_atm"] * 1.01325 - pco2) > 1.0e-7
        or abs(data["si_CO2(g)"] - log_atm - math.log10(data["CO2_phi"])) > 1.0e-7
    ):
        raise ArithmeticError("Water mass, charge or phase constraint failed")
    return dict(
        major_cation_scale=dilution,
        excess_meq_kgw=excess,
        ions_mmol_kgw=ions,
        max_relative_inventory_error=max(errors),
        result=data,
    )


def grid():
    gas = atmosphere("ambient")
    db = resources.files("phreeqc") / "databases" / DATABASE
    return dict(
        solver=Phreeqc().GetVersionString(),
        database=DATABASE,
        database_sha256=hashlib.sha256(db.read_bytes()).hexdigest(),
        ambient_K=gas["temperature_K"],
        pCO2_bar=gas["mole_fractions"]["CO2"] * gas["pressure_bar"],
        source_sha256=gas["source_sha256"],
        pe=-4,
        scenarios=[
            calculate(a, b, c, gas)
            for a, b, c in itertools.product([0.05, 0.25, 1.0], [0.5, 2.0, 10.0], [0.001, 0.01])
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = grid()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pH = [s["result"]["pH"] for s in result["scenarios"]]
    print(len(pH), "water cases, pH", min(pH), "to", max(pH))
