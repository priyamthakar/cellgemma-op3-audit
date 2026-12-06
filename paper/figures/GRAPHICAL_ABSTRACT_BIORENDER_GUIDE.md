# OP3 graphical abstract rebuild guide

Use a **16:9** white canvas (for example, 1920 × 1080 px). Reserve the top 15% for the title and subtitle, the middle 74% for three aligned cards, and the bottom 8% for a full-width takeaway. Leave the remaining space between bands. Allocate the card widths approximately 27%, 34%, and 39%, excluding gutters. Center a slim right-pointing arrow in each gutter.

Use a sans-serif face with bold headings, regular subtitle, and right-aligned numeric values. Set the background to `#FFFFFF`, card fills to `#F5F8FC`, `#EFF8F6`, and `#FDF4F3`, borders to `#CDD4DA`, and text to `#101820`. Use `#D8F4E9` for the takeaway, `#FFA5A2` for the swap result, `#FFE7A1` for truncation, and `#90DCD2` for the local decoder effect.

## Header

```text
Perturbation Foundation Models in Primary Human PBMCs
3-Donor Leave-One-Donor-Out OP3 Benchmark · 28 Unseen Drugs · 13,691 Genes
```

## Left card

Search for “blood collection tube”, “T cell”, “B cell”, “NK cell”, “monocyte”, and “small molecule”. Place the tube beside a two-by-two cell grid. Use a granular lymphocyte for NK and a kidney-shaped nucleus for Myeloid. Place molecule icons below the grid and the two cohort lines underneath.

```text
1. Primary PBMC Screen
T cell
B cell
NK cell
Myeloid
138 Small Molecules (1 µM)
110 Seen | 28 Unseen Drugs
```

## Center card

Search for “neural network” and “curved swap arrows”. Branch the input into two lanes. End the upper lane at mean shift. Connect Stage-1 to Stage-2 in the lower lane. Below, place matching cell icons on either side of the swap label with opposing curved arrows. Label the left cell “Drug A text” and the right cell “Drug B text”. Center “Same matched DMSO control” below both labels, leaving space above the red badge. The 15 comparisons correspond to five frozen configurations across three donors. Stack the adaptation callouts underneath.

```text
2. Causal Gate & 2×2 Adaptation
Mean Shift (~95%)
Stage-1 LLM (+/− Genes, ~5%)
Stage-2 MLP
Exact-Control Drug Swap
Drug A text
Drug B text
Same matched DMSO control
15/15 Frozen Gates: No Drug-Specific Advantage
2×2 QLoRA × Local Decoder
QLoRA: No Rescue (Truncation 70% → 91%)
Local Stage-2: +0.07 to +0.10 r
```

## Right card

**3. Unseen Drug Accuracy (Pearson r)**

Use a shared zero origin and a linear scale. The signed widths below encode the printed scores exactly at 2,000 px per unit of Pearson r. Scale the group uniformly to fit. The final bar extends left of zero. Draw a fine dashed vertical reference at the endpoint of the third bar.

| Label | Printed value | Signed width | Fill |
|---|---:|---:|---|
| Ridge Baseline | 0.270 | 540 px | `#007B78` |
| Tahoe-x1 (70M) Ridge | 0.249 | 498 px | `#6082BE` |
| Fold-Local Mean Shift | 0.248 | 496 px | `#87A4C9` |
| CellGemma + Local (BF16) | 0.185 | 370 px | `#84BBBB` |
| CellGemma + QLoRA + Local | 0.178 | 356 px | `#F2BB49` |
| CellGemma Zero-Shot | -0.001 | −2 px | `#EE8987` |

The QLoRA score shown is for QLoRA paired with the local decoder. Center this caption below the chart.

```text
QLoRA + Tahoe: 0.078 · GT lists aid Stage-2
```

## Takeaway banner

```text
Mean-shift calibration and linear regularization outperform generative Stage-1 modeling on primary PBMCs
```

## Companion raster note

The companion rendered image at `paper/figures/graphical_abstract.png` is `1672 × 941 px` (`16:9`). Against its `448 px` baseline (`Ridge Baseline`), rendered bars `2–5` are approximately `1`, `3`, `5`, and `2 px` shorter than strict linear proportionality; when rebuilding in BioRender or vector software, apply the exact linear signed widths tabulated above (`540`, `498`, `496`, `370`, `356`, and `−2 px`).
