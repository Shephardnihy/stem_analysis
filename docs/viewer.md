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
- **Colormap** (Display, right panel): every matplotlib map and every colorcet map (`cet_*`), with a *reverse* box. The
  five maps you pick most often are listed first under *Frequently used* (counts are kept in the browser's local
  storage). The exported PNG uses the chosen map and the Min / Max range.
- **Line profile** (right panel): tick *Draw line on image* and drag a line on the image (this replaces probe
  dragging while ticked). The plot shows intensity against distance in calibrated units (bilinear sampling, averaged
  across *Width* pixels); it follows frame and pipeline changes. *Clear* removes the line, *CSV* downloads the profile.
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

- Unticked (default for new steps): the step runs only on a patch around the probe. The signal pane shows the exact
  result at the probe. The image pane draws a dashed square around the probe (the **halo**: the area the unmapped
  steps read) and a small inset in its top-right corner with the computed patch, so you can tune a Gaussian, a
  regional average or a detector in about a second, then tick map to apply it everywhere.
- Ticked: the step runs on the whole dataset.

The detector / energy-window step that is created when a file with signal axes opens is already mapped, so the image
exists from the start. Pipelines loaded from a file open unmapped. **Export** and `run_pipeline` always run the full
dataset, whatever `map` says.

Mapped steps form a prefix of the pipeline: ticking a step maps all earlier ones, unticking it unmaps all later ones.
Steps that need the whole dataset (no declared halo, `full`, `dataset`) are locked on, and data with no signal axes
always maps. With the detector centre left on auto, a patch computes its own centre; set it explicitly (the default
step does) for an exact preview.

## Operations

| scope | function receives | returns | examples |
|---|---|---|---|
| `nav` | one 2-D image `(ny, nx)` | one 2-D image | Gaussian, Median, Bin, Crop, FFT, Rotate, Regional average |
| `sig` | one spectrum / pattern `(*signal)` | `(*signal')` | Gaussian along signal, Bin spectrum, Normalize signal, Subtract baseline |
| `reduce` | one spectrum / pattern `(*signal)` | a number (becomes the image) | Virtual detector, Energy window, Integrated intensity |
| `full` | matrix `(T*ny*nx, prod(signal))` | same rows | PCA denoise |
| `dataset` | the `SIState` | an `SIState` | Frame average |

The built-ins live in one file per kind and appear in the Add-step menu under three groups: **Navigation**
(`operations/nav.py`, scope `nav`), **Signal** (`signal.py`, scopes `sig` and `reduce`) and **Full dataset**
(`dataset.py`, scopes `full` and `dataset`). Importing `stem_analysis.operations` registers them; your own ops get
the `category` you give them.

You write the single-unit version; the framework loops over everything else, in chunks of about 64 MB. A per-unit
function must be pure: its result depends only on its input and parameters, with no state kept between calls, and its
output shape must be the same for every unit (a clear error is raised otherwise).

**Parallel runs.** When a step runs over the whole dataset (map ticked, export, `run_pipeline`), the chunks run on a
pool of worker threads, 8 at most (`--workers N`, `stem_analysis.operations.set_workers(n)` or the environment
variable `STEM_ANALYSIS_WORKERS`; 1 = serial). The first chunk runs alone and times the rest: if the whole step would
take under about 0.6 s it stays serial, because threads only pay off for heavy work. Results are identical to a serial
run. Measured on 10 000 patterns of 96 x 96 (8 threads against 1): Median filter 22.9 s to 4.0 s, real-space Gaussian
3.2 s to 1.8 s, a per-pattern Gaussian no gain (1.5 s). Threads help when the work happens inside numpy / scipy over
big arrays, and not for many tiny calls dominated by Python overhead. The probe preview is small and always serial.

### Writing your own

```python
import numpy as np
from scipy import ndimage as ndi
from stem_analysis.operations import operation

@operation("Unsharp mask", category="Mine", scope="nav",
           halo=lambda radius: int(np.ceil(4 * radius)) + 1, radius=(0.5, 20))
def unsharp(img, radius: float = 2.0, amount: float = 1.0):      # one real-space image in, one out
    return img + amount * (img - ndi.gaussian_filter(img, radius))

@operation("Peak channel", category="Mine", scope="reduce")
def peak(spectrum):                                              # one spectrum -> one number
    return spectrum.argmax()
```

Load a file of operations with `--ops my_ops.py`, or import it before `serve()`.

`@operation(name=None, category="Other", *, scope, calib=None, halo=None, **limits)`

| argument | meaning |
|---|---|
| `name`, `category` | menu entry and group (name defaults to the function name) |
| `scope` | required: `nav`, `sig`, `reduce`, `full` or `dataset` |
| `calib` | `callable(params, axes, shape_in, shape_out) -> axes`, updates scale/offset/units (Bin, Crop, FFT use it) |
| `halo` | `nav` only: real-space pixels read beyond each output pixel, an int or `callable(**params)`. Declaring it makes the step runnable on a patch (map unticked). Without it the step is global. `sig` and `reduce` need none. |
| other keywords | `param=(min, max)` limits for that parameter's input |

Numeric parameters get a draggable bar next to the input box. The bar spans the declared `param=(min, max)` limits when
they are modest (a span of 1000 or less); otherwise it covers a soft range around the default, which widens when you
type a larger value in the box. Dragging updates the step as you move, which is quick with `map` unticked.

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
  A `.png` with the same name is written next to it: the final result image (first frame; signal-sum image if signal
  axes remain), 1-99.5 % contrast, drawn with `plot.PlotImage` in the nature style (89 mm wide, 300 dpi, scale bar).
  It uses the colormap and the Min/Max intensity range set in the viewer. A PNG failure is logged and does not fail the `.h5` export.
- **Save pipeline / Load pipeline**: pipeline JSON, loadable on another dataset for consistent processing, also from
  an exported `.h5`. `io.save_pipeline`, `io.load_pipeline` and `io.load_result` do the same from Python.
- **Reading an export**: `io.read_export(path, stage="result")` returns `{"data", "axes", "metadata", "pipeline", ...}`
  for the result, `"original"` or a saved step number; `io.read(path)` (and so the viewer's Open) recognises an export
  and returns its result. `io.is_export(path)` tests a file; `io.load_result(path)` loads everything at once.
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
| `operations/` | `registry.py` (`@operation`), `engine.py` (`apply_step`, `run_pipeline`), `state.py` (`SIState`), built-ins by scope: `nav.py` (real-space images), `signal.py` (spectra / patterns, incl. reduce), `dataset.py` (`full` and `dataset`), shared `calibration.py` |
| `io/` | `readers.py`, `writers.py`, `axes.py` (roles) |

```
raw array -> axes (roles) -> SIState -> pipeline steps (nav | sig | reduce | full | dataset)
   map on:  whole dataset, chunked  -> image pane, export
   map off: probe patch + halos     -> signal pane, image patch
```
