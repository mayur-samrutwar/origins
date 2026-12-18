"""Read the conditions for CH3 association from one pinned MESMER example."""

import hashlib
import re
from xml.etree import ElementTree as ET

from scipy.constants import Boltzmann, torr

SOURCE = "https://raw.githubusercontent.com/MESMER-kinetics/MESMER-code/1690b7c2744d17c9cacd3994717ef1f1e8fa6c3f/examples/2Methyl_to_Ethane/CH3_CH3_to_C2H6.xml"
DIGEST = "d9e36cda84497a4937f6b002016ae33dd69337c37639efe076b5a67290424fc8"
# Comment positions in this exact upstream file. These are diagnostic tables
# only. Never silently include commented data in the primary benchmark.
GROUPS = [
    (None, "Wang", 11),
    (3, "Slagle_II", 102),
    (5, "Slagle_I_Ar", 28),
    (6, "Slagle_I_He", 9),
    (13, "Pereira", 32),
]


def rows(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected file. Use the exact MESMER revision in the protocol.")
    notes = re.findall(rb"<!--(.*?)-->", raw, re.DOTALL)
    for position, name, count in GROUPS:
        if position is None:
            items = ET.fromstring(raw).findall(".//{*}PTpair")
        else:
            body = notes[position].strip()
            if not body.startswith(b"<"):
                body = b"<" + body + b">"
            root = ET.fromstring(b"<root>" + body.replace(b"me:", b"") + b"</root>")
            items = root.findall("PTpair")
        selected = [a for a in items if 100 <= float(a.attrib["T"]) <= 1000]
        if len(selected) != count:
            raise ValueError(f"Selection changed for {name}")
        for i, item in enumerate(selected, 1):
            t = float(item.attrib["T"])
            p = float(item.attrib["P"])
            unit = item.attrib["units"]
            gas = item.findtext("{*}bathGas").strip()
            rate = item.find("{*}experimentalRate")
            if [rate.get(x) for x in ("ref1", "ref2", "refReaction")] != ["CH3", "CH3", "R1"]:
                raise ValueError("Mismatched species or reaction")
            pressure = p * {"Torr": torr, "PPCC": 1.0e6 * Boltzmann * t}[unit]
            condition = {
                "id": f"{name}-{i:03d}",
                "study": name,
                "tier": "primary" if position is None else "archived",
                "gas": gas,
                "T_K": t,
                "pressure": p,
                "unit": unit,
                "P_Pa": pressure,
            }
            yield condition, rate


def conditions(path):
    # Deliberately discard the outcome elements before returning.
    return [condition for condition, _ in rows(path)]
