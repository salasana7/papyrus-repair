# Repairing small gaps in papyrus surfaces

This CPU tool fills rectangular gaps in a tifxyz mesh using the local direction of papyrus layers in an M7 surface prediction. It writes a new mesh, keeps every surrounding point fixed and leaves the original file untouched.

We removed 24 squares from two published surfaces of PHerc. 1447. Inside those squares, Reader V3 recovered **36.5% of labeled ink after repair, up from 23.8% with VC3D inpaint**. Both runs flagged the same number of labeled background pixels. Our method uses an additional input, the public M7 volume.

![Predictions and labels on winding 058](figures/letters.png)

[Download the offline viewer](https://raw.githubusercontent.com/salasana7/papyrus-repair/main/inspect.html) · [View the CT cross-sections](figures/sections.png) · [Check the measurements](REPRODUCE.md)

## Try it

Download and unzip [the repository](https://github.com/salasana7/papyrus-repair/archive/refs/heads/main.zip) and open a terminal in its root directory. Install the packages in requirements.txt. Use a native uint8 M7 Zarr array in Z, Y, X order and a tifxyz mesh in the same scan coordinates at scale 0.25. The example downloads about 112 MB of public data.

```sh
python -m pip install -r requirements.txt
python replay.py cache rerun --download
python fill.py examples/w058/masked cache/m7/0 proposal
```

Open the proposed mesh in VC3D. Inspect the surface against the CT in cross-section before accepting a change. To replace one suspect rectangle on an existing mesh, pass the row, column, height and width in mesh vertices.

```sh
python preview.py examples/w058/published cache/m7/0 single-gap --box 16 304 64 64
```

Use a new output path. The tool skips irregular holes, holes at the border and gaps wider or taller than 96 vertices. The benchmark used 64 × 64 vertices, about 2.21 mm across. Experiments on larger gaps or substantially different voxel sizes would be needed to set reliable limits.

## What changed

Each winding had twelve gaps. We held the boundaries fixed and ran VC3D’s `vc_tifxyz2obj --inpaint`, simple harmonic interpolation and our M7 repair. We also rendered the intact published mesh. Each used the same CT, renderer, Reader V3 weights and tile positions. Recall is measured inside the gaps at a 5% false-positive rate on labeled background per winding.

| Winding | Harmonic | VC3D inpaint | M7 repair | Intact mesh |
|---|---:|---:|---:|---:|
| w058 | 39.0% | 42.1% | **44.9%** | 48.9% |
| w060 | 3.8% | 3.0% | **27.0%** | 28.7% |

![Both windings and their published labels](figures/both-windings.png)

Across the two windings, the repair recovered 136,904 of 375,004 labeled ink pixels. VC3D recovered 89,131. Both flagged 53,818 background pixels. Most of the gain came from w060. Average precision rose from 0.650 to 0.707 on w058 and from 0.297 to 0.537 on w060. It improved in 11 of 20 individually scorable gaps and fell in nine. Three gaps contained only labeled background. One had no pixels inside the certainty mask.

The share of vertices within three voxels of the published surface along its normal rose from **47.7% to 69.4%**. Median normal error improved in 19 of 24 gaps. Large errors above ten voxels fell from 12,100 to 4,604 of 98,304 vertices. The proposed repair can follow the wrong layer.

### CT scans along the repaired surfaces

Each row shows the same region sampled at layer 12 with the same contrast settings. Open a panel for the full resolution. The [offline viewer](inspect.html) marks the boundaries of all twelve gaps per winding.

| Winding | VC3D inpaint | M7 repair | Intact mesh |
|---|---|---|---|
| w058 | ![w058 VC3D inpaint](figures/w058-villa.png) | ![w058 M7 repair](figures/w058-guided.png) | ![w058 intact mesh](figures/w058-published.png) |
| w060 | ![w060 VC3D inpaint](figures/w060-villa.png) | ![w060 M7 repair](figures/w060-guided.png) | ![w060 intact mesh](figures/w060-published.png) |

The cross-sections show w058 gap 4, w060 gap 5 and w060 gap 3. Gap 3 had the largest increase in median normal error.

![Two improvements and a regression in raw CT cross-sections](figures/sections.png)

## How it works

1. Fill each hole with a harmonic surface derived from its perimeter.
2. Sample M7 up to 48 voxels to either side of that estimate. Use the local gradient directions to estimate the tilt of the layers.
3. Solve for a smooth displacement that follows the tilt while leaving the boundary fixed. Refine it toward nearby peaks in the surface prediction.

Ink labels and detector scores do not guide the repair. The test used artificial gaps in two windings of one scroll. It measures recovery relative to a published mesh, without establishing sheet identity or demonstrating new text. The comparison covers VC3D’s geometric inpaint command. It does not cover interactive GrowPatch or expert repairs.

In a secondary check with Reader V4 and overlapping tiles, recall rose from 37.3% to 53.1% on w058 and from 2.6% to 19.5% on w060. See [secondary results](data/secondary-v4.json). The models share a lineage and the examples are the same.

## Verify and reproduce

Run `python check.py` to recompute the primary scores offline from the included meshes, masks and predictions. Run `python test_fill.py` for synthetic tests. [Reproduction instructions](REPRODUCE.md) cover the source data, exact procedure, software and a full detector rerun. [Per-gap results](data/gaps.csv) include losses and unscorable cases.

The [Vesuvius Challenge](https://scrollprize.org/data_browser/PHerc1447) supplied the CT, M7 surface predictions and VC3D tools. [Youssef Nader and collaborators](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) released the reference surfaces and labels. [Domenico Russo](https://github.com/DomRusso2/reader-v3) released the Reader models. Data derivatives are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). AI assistance was used in development and evaluation.
