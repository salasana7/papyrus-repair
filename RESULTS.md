# Repairing 24 gaps in PHerc. 1447

We removed small squares from two published meshes to test how well each method could recover a known surface and the writing on it. We left the CT scan intact. The repair used no ink labels or detector scores.

[Inspect the scores for every gap](data/gaps.csv) · [Reproduce the test](REPRODUCE.md)

## CT scans along the repaired surfaces

Each row shows the same region sampled at layer 12 with the same contrast settings. Click a panel for full resolution. The offline viewer (`inspect.html`) shows the boundaries of all twelve gaps per winding.

| Winding | VC3D inpaint | M7 repair | Intact mesh |
|---|---|---|---|
| w058 | ![w058 VC3D inpaint](figures/w058-villa.png) | ![w058 M7 repair](figures/w058-guided.png) | ![w058 intact mesh](figures/w058-published.png) |
| w060 | ![w060 VC3D inpaint](figures/w060-villa.png) | ![w060 M7 repair](figures/w060-guided.png) | ![w060 intact mesh](figures/w060-published.png) |

The cross-sections show w058 gap 4, w060 gap 5 and w060 gap 3. Gap 3 had the largest increase in median normal error.

![Two improvements and a regression in raw CT cross-sections](figures/sections.png)

## Ink and surface accuracy

Each winding had twelve gaps. We held the boundaries fixed and ran VC3D’s `vc_tifxyz2obj --inpaint`, simple harmonic interpolation and our M7 repair. We also rendered the intact published mesh. Only the M7 repair used the additional surface prediction. Each used the same CT, renderer, Reader V3 weights and tile positions. Recall is measured inside the gaps at a 5% false-positive rate on labeled background per winding.

| Winding | Harmonic | VC3D inpaint | M7 repair | Intact mesh |
|---|---:|---:|---:|---:|
| w058 | 39.0% | 42.1% | **44.9%** | 48.9% |
| w060 | 3.8% | 3.0% | **27.0%** | 28.7% |

![Both windings and their published labels](figures/both-windings.png)

Across the two windings, the repair recovered 136,904 of 375,004 labeled ink pixels. VC3D recovered 89,131. Both flagged 53,818 background pixels. Most of the gain came from w060. Average precision rose from 0.650 to 0.707 on w058 and from 0.297 to 0.537 on w060. It improved in 11 of 20 individually scorable gaps and fell in nine. Three gaps contained only labeled background. One had no pixels inside the certainty mask.

The share of vertices within three voxels of the published surface along its normal rose from **47.7% to 69.4%**. Median normal error improved in 19 of 24 gaps. Large errors above ten voxels fell from 12,100 to 4,604 of 98,304 vertices. A smaller error does not guarantee that the repair stayed on the same layer.

![Where we removed the mesh and how the strokes compare on winding 058](figures/letters.png)

## How it works

1. Fill each hole with a harmonic surface derived from its perimeter.
2. Sample M7 up to 48 voxels to either side of that estimate. Use the local gradient directions to estimate the tilt of the layers.
3. Solve for a smooth displacement that follows the tilt while leaving the boundary fixed. Refine it toward nearby peaks in the surface prediction.

Ink labels and detector scores do not guide the repair. The test used artificial gaps in two windings of one scroll. It measures recovery relative to a published mesh, without establishing sheet identity or demonstrating new text. The comparison covers VC3D’s geometric inpaint command. It does not cover interactive GrowPatch or expert repairs.

In a secondary check with Reader V4 and overlapping tiles, recall rose from 37.3% to 53.1% on w058 and from 2.6% to 19.5% on w060. See [secondary results](data/secondary-v4.json). The models share a lineage and the examples are the same.

The [Vesuvius Challenge](https://scrollprize.org/data_browser/PHerc1447) supplied the CT, M7 surface predictions and VC3D tools. [Youssef Nader and collaborators](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) released the reference surfaces and labels. [Domenico Russo](https://github.com/DomRusso2/reader-v3) released the Reader models. Data derivatives are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). AI assistance was used in development and evaluation.
