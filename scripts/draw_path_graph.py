"""Draw the README's knowledge-graph figure from a served ranking.

Every node and edge comes from the explanation paths in one ``data/serving``
bundle; nothing is added or removed. Standard library only:

    python scripts/draw_path_graph.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "data" / "serving" / "36691.json"  # breast cancer
OUTPUT = ROOT / "docs" / "figures" / "breast-cancer-graph.svg"
HIGHLIGHT = ("Gefitinib", "EGFR")  # the example path explained in the README

W, H = 1240, 960
CX, CY = W / 2, 500
INK, MUTED, SURFACE = "#1f2328", "#59636e", "#fbfaf6"
DRUG, GENE, DISEASE = "#c1440e", "#2f6fc4", "#1d7f4a"
# Around the circle: drugs that share a protein sit next to each other.
ORDER = {
    "Gefitinib": ["GSDMB", "EGFR", "RAPH1"],
    "Adalimumab": ["LRRFIP1", "TNF", "POU2F1"],
    "Abatacept": ["PARP1"],
    "Pazopanib": ["VEGFC", "FLT1", "VEGFB"],
    "Donepezil": ["GRIN2D", "ACHE", "ARF1"],
    "Hydroxyurea": ["EEF2", "MDM2", "RIF1"],
    "Trabectedin": ["CYP2D6", "CYP3A4", "PTGS1"],
    "Meloxicam": ["PTGS2", "PDZK1"],
    "Quinine": ["SLCO1B1"],
    "Ketoconazole": ["CYP17A1", "CYP1B1", "CYP19A1"],
}
GAP = 0.5  # space between neighbouring drugs, in protein slots
NUDGE = {"Quinine": 0.12}  # radians, so no edge passes behind an unrelated protein


def point(angle: float, rx: float, ry: float) -> tuple[float, float]:
    return CX + rx * math.cos(angle), CY + ry * math.sin(angle)


def main() -> None:
    bundle = json.loads(BUNDLE.read_text())
    disease = bundle["disease_name"]
    rank = {c["drug_name"]: c["rank"] for c in bundle["candidates"]}
    edges: dict[tuple[str, str], str] = {}
    for candidate in bundle["candidates"]:
        for path in candidate["explanation_paths"]:
            for step in path["steps"]:
                edges[step["source_name"], step["target_name"]] = step["display_relation"]

    inner = {a for a, b in edges if b == disease}
    placed = [g for genes in ORDER.values() for g in genes]
    if set(ORDER) != set(rank) or sorted(placed) != sorted(inner):
        raise SystemExit("ORDER no longer matches the served bundle; update the layout")

    pos = {disease: (CX, CY)}
    angle: dict[str, float] = {}
    step = 2 * math.pi / (len(placed) + GAP * len(ORDER))
    cursor = -math.pi / 2 - step
    for drug, genes in ORDER.items():
        for i, gene in enumerate(genes):
            angle[gene] = cursor + i * step
            out_by = 40 if len(genes) == 3 and i == 1 else 0  # stagger tight triples
            pos[gene] = point(angle[gene], 305 + out_by, 236 + out_by)
        angle[drug] = cursor + (len(genes) - 1) * step / 2
        pos[drug] = point(angle[drug] + NUDGE.get(drug, 0), 545, 415)
        cursor += (len(genes) + GAP) * step
    middle: dict[str, list[str]] = {}
    for (a, b) in edges:
        if a not in pos and b in inner:
            middle.setdefault(a, []).append(b)
    for gene, targets in middle.items():
        drug = next(a for a, b in edges if b == gene and a in rank)
        toward = sum(angle[t] for t in targets) / len(targets)
        angle[gene] = (toward + angle[drug]) / 2
        inset = 0
        while any(abs(angle[gene] - angle[g]) < 0.12 for g in middle if g != gene and g in pos):
            angle[gene] += 0.12
            inset += 22
        pos[gene] = point(angle[gene], 435 - inset, 334 - inset)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d" '
        'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
        f'<title id="t">Knowledge-graph paths behind the {escape(disease)} ranking</title>',
        f'<desc id="d">{len(rank)} ranked drugs connect to {escape(disease)} through '
        f"{len(pos) - len(rank) - 1} proteins and {len(edges)} PrimeKG relations.</desc>",
        f'<rect width="{W}" height="{H}" rx="14" fill="{SURFACE}"/>',
    ]
    hot = {(HIGHLIGHT[0], HIGHLIGHT[1]), (HIGHLIGHT[1], disease)}
    for (a, b), relation in sorted(edges.items(), key=lambda e: e[0] in hot):
        (x1, y1), (x2, y2) = pos[a], pos[b]
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        if a in inner and b in inner:  # neighbours on one ring: bow outwards
            mx, my = mx + (mx - CX) * 0.3, my + (my - CY) * 0.3
        colour, width, dash = "#a9b4c2", 1.6, ""
        if a in rank:
            colour = "#d98a68"
        elif b != disease:
            colour, dash = GENE, ' stroke-dasharray="5 4"'
        if (a, b) in hot:
            colour, width = DRUG, 4
        out.append(
            f'<path d="M{x1:.1f} {y1:.1f}Q{mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}" fill="none" '
            f'stroke="{colour}" stroke-width="{width}"{dash}/>'
        )

    boxes: list[tuple[float, float, float, float, str]] = []

    def pill(name: str, label: str, size: int, fill: str, stroke: str, ink: str, bold: bool) -> None:
        x, y = pos[name]
        w, h = len(label) * size * 0.62 + 18, size + 13
        for bx, by, bw, bh, other in boxes:
            if abs(x - bx) < (w + bw) / 2 and abs(y - by) < (h + bh) / 2:
                raise SystemExit(f"{name} overlaps {other}; adjust the layout")
        boxes.append((x, y, w, h, name))
        out.append(
            f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}" height="{h}" rx="{h / 2}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{3 if name in HIGHLIGHT else 1.6}"/>'
            f'<text x="{x:.1f}" y="{y + size * 0.35:.1f}" font-size="{size}" text-anchor="middle" '
            f'fill="{ink}"{" font-weight=" + chr(34) + "600" + chr(34) if bold else ""}>{escape(label)}</text>'
        )

    for name in pos:
        if name != disease and name not in rank:
            pill(name, name, 14, "#ffffff", DRUG if name in HIGHLIGHT else GENE, INK, name in HIGHLIGHT)
    for name, r in rank.items():
        pill(name, f"{r}  {name}", 17, DRUG, DRUG, "#ffffff", True)
    pill(disease, disease, 22, DISEASE, DISEASE, "#ffffff", True)

    x = 28
    for fill, stroke, label in ((DRUG, DRUG, "Drug, with model rank"), ("#ffffff", GENE, "Protein"), (DISEASE, DISEASE, "Disease")):
        out.append(
            f'<rect x="{x}" y="22" width="26" height="16" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>'
            f'<text x="{x + 34}" y="35" font-size="15" fill="{MUTED}">{label}</text>'
        )
        x += 34 + len(label) * 8 + 22
    y = 22
    for colour, dash, label in (("#d98a68", "", "Drug acts on protein"), (GENE, "5 4", "Protein interaction"), ("#a9b4c2", "", "Associated with disease")):
        out.append(
            f'<path d="M{W - 232} {y + 8}h30" stroke="{colour}" stroke-width="2.5" stroke-dasharray="{dash}"/>'
            f'<text x="{W - 194}" y="{y + 13}" font-size="15" fill="{MUTED}">{label}</text>'
        )
        y += 23
    out.append("</svg>")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(out) + "\n")
    print(f"{OUTPUT.relative_to(ROOT)}: {len(pos)} nodes, {len(edges)} edges")


if __name__ == "__main__":
    main()
