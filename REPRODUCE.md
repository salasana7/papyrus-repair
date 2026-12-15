# Reproduce the test

## Check the saved results offline

Use Python 3.11 or newer in a fresh environment. The test machine used Python 3.14.2, NumPy 2.4.4, SciPy 1.18.1, Pillow 12.1.1 and Zarr 3.4.2.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check.py
python test_fill.py
```

This verifies file hashes and recomputes the geometry and ink numbers from actual mesh coordinates, detector logits, ink masks and certainty masks. The second script runs three synthetic tests. Neither script needs a GPU or model weights. The source data are two windings of the same scroll. Tests on other scrolls are still needed.

## Repeat the repairs from the original surface prediction

```sh
python replay.py cache rerun --download
```

The download includes about 112 MB of public PHerc. 1447 M7 blocks. To use a local cache, omit `--download`. Put the Zarr group at `cache/m7` with native array `cache/m7/0`. Input hashes are checked before use. Supply a new output directory on every run. The program reads each damaged mesh, fills its holes, then compares all coordinates with the saved output. It also checks a harmonic fill with the same edges. No ink labels, published interior coordinates or target scores enter either fit.

## Repair your own mesh

Use a tifxyz mesh at scale 0.25 and a native-resolution M7 Zarr array in the same scan coordinates. The array must have unsigned 8-bit values in Z, Y, X order. The example paths below work after you [repeat the repairs](#repeat-the-repairs-from-the-original-surface-prediction). Substitute your mesh and matching M7 paths for your own scan. Choose a new output directory each time.

To fill existing holes, run the following command. It keeps all surrounding points fixed and writes the new mesh and a `repair.json` report to `proposal`.

```sh
python fill.py examples/w058/masked cache/m7/0 proposal
```

To replace a suspect rectangle, pass the starting row, column, height and width in mesh vertices.

```sh
python preview.py examples/w058/published cache/m7/0 single-gap --box 16 304 64 64
```

Open the output in VC3D and inspect the CT cross-sections before accepting a change. The tool skips irregular holes, holes at the border and gaps wider or taller than 96 vertices. We tested 64 × 64 vertices, about 2.21 mm across. Performance on larger gaps and at different voxel sizes is unknown.

## Repeat the detector run

Install [Villa](https://github.com/ScrollPrize/villa) with its Python ink dependencies and build vc_render_tifxyz. This experiment used the vesuvius/src/vesuvius layout at e2dd154515b4ad8ff6c2a54d647eaff4f4fab887 with our optional CPU tiling patch f98c0ba17801c79e832b992796093320c94a83a8. The included slab.py supplies the CPU operation directly. Download [Reader V3](https://huggingface.co/domenicor046/reader-v3) separately. The script checks the expected checkpoint digest. The local run used CPU PyTorch 2.11.0.

```sh
python replay.py cache new-ink-run --download \
    --source /path/to/villa/vesuvius/src/vesuvius \
    --weights /path/to/reader-v3.pth \
    --render /path/to/vc_render_tifxyz
```

This adds about 1.38 GB of public CT chunks and writes fresh renders. It reconstructs the proposed and harmonic meshes and uses the saved VC3D and published meshes. It reports pixel differences and independently scores the new ink maps. Library versions, arithmetic precision and renderer builds can affect exact parity. The source hashes, measured layer alignment and complete per-hole outcomes are under data and examples.

To independently repeat the VC3D reference, run the following command for each winding. The explicit flag matters.

```sh
vc_tifxyz2obj examples/w058/masked w058.obj --inpaint
vc_tifxyz2obj examples/w060/masked w060.obj --inpaint
```

The test used the bundled macOS VC3D command. The [solver](https://github.com/ScrollPrize/villa/blob/17502fdecc41d2575fd709312516b7c0d146a710/volume-cartographer/core/src/InpaintSurface.cpp) interpolates from the mesh and then optimizes geometric penalties. The comparison uses the OBJ vertices at their original grid coordinates. Map each `vt u v` to column `round(u/4)` and row `round(v/4)`, taking the corresponding `v` record as XYZ. Confirm that the outside vertices agree and copy the unmodified outside values back. The comparison does not cover GrowPatch or manual repair. Our method has extra input in the form of M7.

## What was hidden

The [source meshes and labels](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) are from Youssef Nader's PHerc. 1447 dataset. The [CT and M7 volume](https://scrollprize.org/data_browser/PHerc1447) are from the Vesuvius Challenge, volume 20250521151220, native 8.64 µm. No ink weights were fitted or fine-tuned. The published geometry and M7 may share inputs. The benchmark tests whether a known surface can be recovered after deleting coordinates. It cannot prove the true material identity of every point.

The test took 288 × 384 mesh vertices per winding starting at row 768, column 408 in w058 and row 168, column 648 in w060. We chose the highest certainty coverage among complete crops at stride 24 using the certainty mask alone. Each of the twelve 96 × 96 grid cells lost its middle 64 × 64 vertices. Each deleted square is about 2.21 mm across. See the [test plan](data/protocol.md) and [scoring rule](data/measure.md).

For geometry, project each coordinate error onto the unit normal of the published surface at the same grid vertex. A small projected error can hide tangential drift, so the tables also include Euclidean error. The first and last samples in a hole are at distances of one grid step from retained anchors. Outside points must remain identical. A vertex farther than ten voxels from the reference plane indicates a large discrepancy. It does not prove a sheet switch.

Use 24 layers and linear surface interpolation. Read layers 20 through 04 in descending order. For each 384 × 384 tile, clip at the first and 99th percentiles and standardize with the median and scaled median absolute deviation. Smooth the logits with a Gaussian of sigma four pixels. For the pixel test take the middle 256 × 256 render pixels of each tile, intersect with the certainty mask and use label intensity above 127 as ink. Interpolation near the edges can mix reconstructed and retained samples. Set a separate threshold on each map for the same 5% background budget per winding. This measures discrimination with labels available to the evaluator. It is not an operating threshold for unread scrolls. Report average precision as well. A hole with no positive or negative examples has no per-hole recall or precision estimate. Such pixels still count in the pooled winding score where applicable.

All images and surface derivatives retain the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) attribution to the original contributors. Changes include cropping, removing vertices, inferring new positions, rendering, scoring and comparison graphics. Reader V3 and V4 are by Domenico Russo. No model checkpoints are redistributed.

## Optional second detector

After looking at the V3 outputs we repeated inference on the same meshes using [Reader V4](https://huggingface.co/domenicor046/reader-v4) and 50% overlap with Hann weights. V4 uses the same model architecture. The second checkpoint replaces the entire state dictionary. This checks sensitivity to a different reader and tiling scheme on the same examples.

```sh
python secondary.py new-ink-run --source /path/to/villa/vesuvius/src/vesuvius \
    --weights /path/to/reader-v3.pth --v4 /path/to/reader-v4.pth
```

The expected secondary scores are in data/secondary-v4.json. The primary offline verifier uses only the V3 arrays.

## Inspection viewer

Open inspect.html in a browser. It includes the full two fields as 8-bit displays with raw probability maps converted from the smoothed logits. The CT view and [surface comparisons](RESULTS.md) use plane 12. Subtract 50 from each intensity, multiply by 1.8, clip to 0–255 and convert to unsigned 8-bit grayscale. The surface comparison panels are the same PNG files embedded in the viewer. Toggles only affect the display. The warmer outline marks the boundary of each hidden region. A region can lack labels even when CT is available. The exact scores use the full-precision arrays.
