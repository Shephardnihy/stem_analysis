# SI viewer

A local web app for looking at, processing and saving multidimensional STEM data: single images, image stacks,
EELS/EDS spectrum images, 4D-STEM and multi-frame spectrum images. It runs a small tornado server on your machine
and opens in the browser; nothing leaves the computer.

## Start

```powershell
uv run python -m stem_analysis.viewer                       # empty viewer, open a file in the page
uv run python -m stem_analysis.viewer data.dm4 --port 8765
uv run python -m stem_analysis.viewer data.npy --ops my_ops.py
```

`stem-analysis-viewer` is the same command as an installed script. From Python:

```python
from stem_analysis.viewer import serve
serve("data.dm4")            # or serve(array)
```

Files are read with rosettasciio (`.dm3/.dm4`, `.emd`, `.h5`, `.mrc`, ...) or `np.load` (`.npy`). Use the box
"paste a file path" to open a large file without uploading it; uploads are streamed to disk, so a 2 GB `.npy` works
too. Closing the tab frees the data in memory after a few seconds.

## Data model

Every dataset is a spectrum image with shape `(T, ny, nx, *signal)`:

| Data | Axes |
|---|---|
| image | 2 nav |
| image stack | time + 2 nav |
| EELS / EDS SI | 2 nav + 1 signal |
| 4D-STEM | 2 nav + 2 signal |
| multi-frame SI | time + 2 nav + signal |

Each axis has a role: `nav` (real-space scan, exactly two), `sig` (spectrum or pattern, at most two) or `time`
(at most one, shown as the frame slider). Roles are guessed on opening and can be edited in the **Axes** table
(scale, offset and units too). Invalid combinations stay pending, with a message, until the set is valid, so you can
swap roles freely.

## Panes

- **Image**: the displayed step's image (the signal-sum image if it still has signal axes). Click or drag to move the
  probe; wheel zooms, drag pans, double-click refits. Contrast uses the histogram and display controls on the right.
- **Signal**: the spectrum or pattern at the probe (average over a (2r+1)² box, or the mean/max over the scan).
  Detector rings and energy-window handles edit the parameters of the first *Virtual detector* / *Energy window* step.
- **Analysis** (left): the pipeline.

## Pipeline

A pipeline is a list of steps; each takes a whole spectrum image and returns one. Steps can be added from the menu,
reordered, disabled, removed, previewed (the ◉ button shows that step's result; new steps go after it) and flagged
**save** (keep that intermediate in the export). The menu lists only operations valid at the insertion point.

Memory: results that still have signal axes are large, so only the displayed step, the step feeding the signal pane,
steps flagged save and the newest result stay cached. Others are recomputed when needed. On a 2.1 GB 4D file,
a real-space Gaussian plus an ADF image takes about 12 s and peaks at about 4.4 GB.

### map checkbox: fast parameter checks

Each step has a **map** checkbox.

- Ticked (default): the step runs on the whole dataset.
- Unticked: the step runs only on a patch around the probe. The signal pane shows the exact result at the probe and the
  image pane overlays the patch (outlined), so you can tune a Gaussian, a regional average or a detector in about a
  second, then tick map to apply it everywhere.

Mapped steps form a prefix of the pipeline: ticking a step maps all earlier ones, unticking it unmaps all later ones.
Steps that need the whole dataset (no declared halo, `full`, `dataset`) are locked on, and data with no signal axes
always maps. With the detector centre left on auto, a patch computes its own centre; set it explicitly (the default
step does) for an exact preview.

## Operations

| scope | function receives | returns | examples |
|---|---|---|---|
| `nav` | block `(M, ny, nx)`, or one 2-D image with `per_item=True` | same rank | Gaussian, Median, Bin, Crop, FFT, Rotate, Regional average |
| `sig` | block `(N, *signal)` | `(N, *signal')` | Gaussian along signal, Bin spectrum, Normalize signal, Subtract baseline |
| `reduce` | block `(N, *signal)` | `(N,)` (becomes the image) | Virtual detector, Energy window, Integrated intensity |
| `full` | matrix `(T*ny*nx, prod(signal))` | same rows | PCA denoise |
| `dataset` | the `SIState` | an `SIState` | Frame average |

The framework loops over everything else, in chunks of about 64 MB.

### Writing your own

```python
import numpy as np
from scipy import ndimage as ndi
from stem_analysis.operations import operation

@operation("Unsharp mask", category="Mine", scope="nav", per_item=True,
           halo=lambda radius: int(np.ceil(4 * radius)) + 1, radius=(0.5, 20))
def unsharp(img, radius: float = 2.0, amount: float = 1.0):      # one real-space image in, one out
    return img + amount * (img - ndi.gaussian_filter(img, radius))

@operation("Peak channel", category="Mine", scope="reduce")
def peak(block):                                                 # (N, channels) -> (N,)
    return block.argmax(axis=1)
```

Load a file of operations with `--ops my_ops.py`, or import it before `serve()`.

`@operation(name=None, category="Other", *, scope, batch=None, per_item=False, calib=None, halo=None, **limits)`

| argument | meaning |
|---|---|
| `name`, `category` | menu entry and group (name defaults to the function name) |
| `scope` | required: `nav`, `sig`, `reduce`, `full` or `dataset` |
| `batch`, `per_item` | block per call (default) or one unit per call |
| `calib` | `callable(params, axes, shape_in, shape_out) -> axes`, updates scale/offset/units (Bin, Crop, FFT use it) |
| `halo` | `nav` only: real-space pixels read beyond each output pixel, an int or `callable(**params)`. Declaring it makes the step runnable on a patch (map unticked). Without it the step is global. `sig` and `reduce` need none. |
| other keywords | `param=(min, max)` limits for that parameter's input |

Parameters come from the function signature: `float`, `int`, `bool`, `Literal[...]` and `str` become number inputs,
checkboxes, dropdowns and text boxes, with the default value as the start. A parameter called `state` receives the
`SIState` (for example `state.center()`) and gets no input.

## Notebooks

The same engine runs without the viewer:

```python
from stem_analysis.operations import run_pipeline
from stem_analysis.io import load_pipeline

final = run_pipeline(data, load_pipeline("pipeline.json"))           # SIState: .data, .axes
final, states = run_pipeline(data, steps, intermediates=True)
```

`data` is an `SIState` or an array of shape `(ny, nx)`, `(T, ny, nx)` or `(T, ny, nx, *signal)`. Notebook runs are always
on the whole dataset (`map` only affects the viewer).

## Save and export

- **Export (.h5)**: one HDF5 file with the original data (not a copy of the raw file) and its metadata, the pipeline
  with parameters, the intermediates you flagged (or all), the final result, and calibration. The "Save to" path is
  editable, with a Choose location dialog and an overwrite prompt.
- **Save pipeline / Load pipeline**: pipeline JSON, loadable on another dataset for consistent processing, also from
  an exported `.h5`. `io.save_pipeline`, `io.load_pipeline` and `io.load_result` do the same from Python.
- Old pipelines with a per-step "apply over signal" setting are no longer accepted; use a `sig` operation instead.

## Troubleshooting

The **Server and browser errors** button (bottom of the page) opens a console with every warning and error from the
server and the page. They are also printed in the terminal and written to `~/.stem_analysis/viewer.log`.

## Code layout (`src/stem_analysis/`)

| Path | Role |
|---|---|
| `viewer/server.py` | tornado routes, upload, export, dataset registry, CLI |
| `viewer/sidata.py` | `SIDataset`: raw array, axis roles, calibration |
| `viewer/pipeline.py` | background runner, cache policy, preview, patch (`local`) runs |
| `viewer/static/si.html` | the single page |
| `viewer/errorlog.py`, `static/console.js` | error log and in-page console |
| `operations/` | `registry.py` (`@operation`), `engine.py` (`apply_step`, `run_pipeline`), `state.py` (`SIState`), built-ins in `builtin.py`, `si_ops.py`, `signal.py` |
| `io/` | `readers.py`, `writers.py`, `axes.py` (roles) |

```
raw array -> axes (roles) -> SIState -> pipeline steps (nav | sig | reduce | full | dataset)
   map on:  whole dataset, chunked  -> image pane, export
   map off: probe patch + halos     -> signal pane, image patch
```
