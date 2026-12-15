# Papyrus repair

This CPU tool fills small gaps in a digital model of a papyrus scroll. It uses M7 surface predictions to follow the curve of the papyrus and saves the repair as a separate mesh.

We simulated 24 gaps across two windings of PHerc. 1447. At the same false-positive rate, Reader V3 detected **36.5% of the labeled ink** inside the gaps with our repair, compared with **23.8% with VC3D inpaint**. Most of the gain came from winding 060.

![Reader V3 ink predictions on both windings after VC3D inpaint and M7 repair, alongside the intact surfaces and published labels](figures/both-windings.png)

[See the CT comparisons and failures](RESULTS.md) · [Check the results](REPRODUCE.md)

## Try it

[Download and unzip the project](https://github.com/salasana7/papyrus-repair/archive/refs/heads/main.zip). Open `inspect.html` to explore all 24 repairs offline.

To repeat the repairs, run these commands from the project folder with Python 3.11 or newer. The example downloads about 112 MB.

```sh
python -m pip install -r requirements.txt
python replay.py cache rerun --download
```

Open `rerun/w058/guided` in VC3D. Check the repair against the CT before using it. The tool can follow the wrong layer.

[Repair your own mesh](REPRODUCE.md#repair-your-own-mesh)

## Credits

The [Vesuvius Challenge](https://scrollprize.org/data_browser/PHerc1447) supplied the CT, M7 surface predictions and VC3D tools. [Youssef Nader and collaborators](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) released the reference surfaces and labels. [Domenico Russo](https://github.com/DomRusso2/reader-v3) released the Reader models. Data derivatives are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). AI assistance was used in development and evaluation.
