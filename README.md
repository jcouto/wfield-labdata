# wfield-labdata

[``labdata``](https://github.com/jcouto/labdata) plugin for widefield calcium imaging analysis

Look at the documentation for labdata [here](https://jcouto.github.io/labdata-docs)

**Analysis pipeline:** `WfieldParameters`, `WfieldStack` (with [`wfield`](https://github.com/jcouto/wfield) or `cids`)

**Atlas registration:** `WidefieldAtlas`, `WidefieldAtlasTransform`

**Two-photon registration:** `ImagingReference`, `TwoPhotonReferenceAlignment`, `CellSegmentationAtlas`

**Stimulus responses:** `WidefieldResponse`, `WidefieldResponse.Projection`

---

## Prerequisites

- `labdata` installed and configured (`database`, `storage`, `scratch_path`, `local_paths` in `user_preferences.json`)
- `wfield` package installed (`pip install wfield` or from source)
- `cids` installed (`pip install git+https://github.com/jcouto/cids.git`) to run `WfieldStack` with `backend='cids'`
- or run everything in the container (`containers/labdata-wfield.sdef`, see [Running in a container](#running-in-a-container)), which has both
- Widefield data already ingested into the `Widefield` table

---

## Plugin instalation

Like any other ``labdata`` plugin: Clone the repository and add the path to `~/.labdata/user_preferences.json` under `plugins`:

```json
{
  "plugins": {
    "pwfield@your_project": "/path/to/wfield-labdata/analysis"
  }
}
```

Then load it at the start of a session:

```python
from labdata import *
pwfield.WfieldParameters()
```

---

## Processing a widefield dataset

### Step 1 — Find the Widefield entry

```python
Widefield()   # list all entries

key = dict(subject_name='subject001', session_name='2024-01-15')
key = (Widefield & key).fetch1("KEY")
```

### Step 2 — Insert WfieldParameters

```python
WfieldParameters.insert1(dict(**key, wfield_analysis_id=0))
```

All fields have sensible defaults (see reference table below). Override only what you need:

```python
WfieldParameters.insert1(dict(
    **key,
    wfield_analysis_id=1,
    k=100,                    # fewer SVD components
    mask_std_threshold=3,     # auto-generate brain mask
    motion_correction='none', # skip motion correction
))
```

`wfield_analysis_id` lets you store multiple parameter sets for the same dataset — increment it for each run.

To run the analysis with `cids` instead of `wfield`, set `backend` (see [wfield or cids](#wfield-or-cids)):

```python
WfieldParameters.insert1(dict(**key, wfield_analysis_id=2, backend='cids'))
```

### Step 3 — Run the analysis

```python
# Run for this specific entry
WfieldStack.populate(key & 'wfield_analysis_id=0')

# Or populate all pending entries
WfieldStack.populate(display_progress=True)
```

The pipeline:
1. Motion correction (default: ECC algorithm)
2. Mean projection across frames
3. Brain mask generation
4. Approximate SVD decomposition
5. Hemodynamic correction (multi-channel data only)
6. Computes pixelwise projections (`var`) stored in `WfieldStack.Projection`
7. Saves `U`, `SVT`, `motion`, `mean_proj` (+ `SVTcorr`/`T`/`rcoeffs` if multi-channel) to a `.npz` file uploaded via `AnalysisFile`

### Step 4 — Load results

```python
entry = WfieldStack & key & 'wfield_analysis_id=0'

# Load as SVDStack (reconstructs frames on demand)
stack = entry.open()

stack.shape          # (nframes, height, width)
stack[0]             # single frame, shape (H, W)
stack[0:100]         # 100 frames, shape (100, H, W)
stack.mean()         # pixelwise mean image
stack.std()          # pixelwise std image
stack.mean_proj      # mean projection stored during make()
stack.motion         # XY motion shifts, shape (nframes, 2, nchannels)
stack.fs             # frame rate (Hz)

# Load the raw npz (access all stored arrays)
res = entry.load()
res.files             # ['U', 'SVT', 'motion', 'mean_proj', ...]
res['SVTcorr']        # hemodynamic-corrected SVT (multi-channel only)
```

`open()` uses `SVTcorr` by default for multi-channel data. Pass `use_corrected=False` to use the raw `SVT` instead.

Add or query projections via the part table — `proj_name` is a free-form string:

```python
stack.projections['var']    # pixelwise variance (computed during make())

WfieldStack.Projection.insert1(dict(**key, wfield_analysis_id=0,
                                    proj_name='my_mask', proj=my_image))
```

---

## WfieldParameters field reference

| Field | Default | Description |
|---|---|---|
| `wfield_analysis_id` | — | Integer key; increment to store multiple runs per dataset |
| `backend` | `'wfield'` | Library that runs the analysis: `'wfield'` or `'cids'` |
| `motion_correction` | `'ecc'` | Algorithm: `'2d'`, `'ecc'`, `'normcorr'`, `'none'` (wfield); `'rigid_rotation'` (cids) |
| `motion_conv_kernel` | `NULL` | Optional convolution kernel applied before motion correction |
| `decomposition` | `'approx'` | SVD algorithm: `'approx'` (fast) or `'pmd'` |
| `k` | `200` | Number of SVD components |
| `atlas` | `'dorsal_cortex'` | Brain atlas name (legacy field, see `WidefieldAtlas`) |
| `exclude_mask` | `NULL` | Binary mask — pixels set to 1 are excluded from SVD |
| `functional_channel` | `0` | Channel index carrying the functional signal (470 nm) |
| `nframes_decimate` | `15` | Temporal decimation factor for the mean frame used in SVD |
| `chunk_size` | `512` | Frames processed per chunk |
| `mask_std_threshold` | `NULL` | If set, auto-generates a brain mask by thresholding pixel std |
| `match_to_session` | `NULL` | Optional link to a `Session` entry for behavioural alignment |

---

## wfield or cids

`WfieldParameters.backend` chooses the library `WfieldStack.populate()` uses:

- `'wfield'` (default): motion correction, approximate SVD and hemodynamic correction with [`wfield`](https://github.com/jcouto/wfield) (Couto et al. 2021), as described above.
- `'cids'`: [`cids`](https://github.com/jcouto/cids) `cids.widefield.run_widefield` — rigid registration with rotation on the functional channel (applied to every channel), baseline drift of each channel divided out, dF/F, compression (an SVD of every frame, or local low-rank denoising re-compressed over the frame), the band hemodynamic correction (below), and a check of how much of the raw dF/F the compression explains. It runs with `device='auto'`: an NVIDIA card (with cupy), else the GPU of an Apple silicon Mac (with MLX), else the CPU.

Both write the same arrays to the `.npz`, so `open()`, `load()`, the projections and the dashboard work the same for both:

| Array | wfield | cids |
|---|---|---|
| `U` | `(H, W, k)` | `(H, W, k)` |
| `SVT` | `(k, frames × channels)`, channels interleaved | the same (`SVT[:, c::nchannels]` is channel `c`) |
| `SVTcorr` | hemodynamic-corrected, `(k, frames)` | the same |
| `motion` | `(3, channels, frames)`: x, y, rotation | the same (shift of the frame centre, rotation in degrees); every channel has the same motion |
| `mean_proj` | mean of the motion-corrected frames | the baseline F0 of each channel |

The cids results also hold the rest of what cids saved (`shifts`, `baseline`, `mask`, `channel_gain`, `hemo_coefficients`, `hemo_T` for the SVD, `singular_values`, `qc_compression_r2`, ...; sparse arrays are left out), and its settings and timings as JSON in `cids_attrs` (`json.loads(str(res['cids_attrs']))`). `wfield`'s `T` and `rcoeffs` are only in the wfield results. For cids, `WfieldStack.explained_variance` is the median over the mask of the R² of the raw dF/F by the SVD or the local denoising (before re-compression).

How cids uses the `WfieldParameters` fields:

| Field | With `backend='cids'` |
|---|---|
| `k` | number of SVD components |
| `functional_channel` | the functional channel; with 2 or more channels, the next one is the isosbestic |
| `motion_correction` | `'rigid_rotation'`: cids' rigid registration with rotation (any value but `'none'` does the same); `'none'`: no registration |
| `exclude_mask` | pixels set to 1 are left out of the SVD |
| `mask_std_threshold` | threshold of cids' activity mask (`cids.widefield.activity_mask`); NULL: no activity mask |
| `chunk_size` | frames read at a time |
| `decomposition` | `'approx'`: SVD with `k` components. `'pmd'`: local low-rank denoising (patches with as many components as their signal needs), then re-compressed over the frame (`cids.widefield.recompress`) into one dense `U`, the channels and the corrected components together, keeping all but 0.1% of each pixel's energy (`k` is not used) |
| `motion_conv_kernel`, `nframes_decimate` | not used |

Hemodynamic correction:

- wfield: one regression coefficient per pixel, both channels filtered 0.1 Hz to `frame_rate/2 - 2`.
- cids: the band correction — a coefficient per pixel in each of four frequency bands split at 1, 4 and 8 Hz (an edge is kept only if 1.3× the edge is below Nyquist, so at 30 Hz all three are used), after delaying the isosbestic channel to line up with the functional one (`channel_delay`, saved as `hemo_delay` in `cids_attrs`); both channels high-passed at 0.1 Hz, the isosbestic low-passed at 14 Hz. The coefficients are in `hemo_coefficients` (bands, H, W).

**Updating an existing database:** `backend` is a new column. Add it once (rows that exist get `'wfield'`):

```python
WfieldParameters.alter()
```

Until then the plugin runs everything with wfield, and the dashboard only offers `backend='wfield'`.

---

## Running in a container

`containers/labdata-wfield.sdef` builds an Apptainer image with labdata, wfield, cids, and cupy with the CUDA 12 libraries (for cids on an NVIDIA card). `WfieldStack`, `CellSegmentationAtlas` and `CidsCompute` name it as their container (`labdata-wfield`), so `labdata run` picks it.

```bash
labdata build-container containers/labdata-wfield.sdef --upload
```

The plugin is not in the image; send it with `--plugins`:

```bash
labdata run populate -t <remote> --plugins pwfield -- pwfield.WfieldStack -i labdata -p 1 \
    -r "pwfield.WfieldParameters & dict(subject_name='subject001')"
```

Use one process (`-p 1`): cids and numba already use every core of the job.

cids chooses its device itself (`device='auto'`): the card when the container sees one, the CPU otherwise. `WfieldStack` asks for a GPU (`cuda = True`), so its populate jobs run the container with the card (labdata reads `cuda` and `name` from the table since commit 9ee8d12). With `backend='wfield'` the card is not used. The jobs use the options of the remote for the `cids` analysis (`name = 'cids'`), the same as `CidsCompute`; give the remote a `cids` entry with a GPU queue, e.g. in its `analysis_options`:

```json
"cids": {"queue": "gpu-cost"}
```

Without it they use the default queue of the remote. The CUDA 12.6 libraries in the image need an NVIDIA driver of version 525 or later.

## Cell segmentation with cids

`CidsCompute` segments two-photon and miniscope datasets with cids, the same way `Suite2pCompute` and `CaimanCompute` of labdata do, and stores the results in `CellSegmentation` (algorithm `cids`), so `CellSegmentationAtlas` and the dashboards read them as they read the others. It lives in this plugin for now. Add it to the analyses of the preference file:

```json
"compute": {"analysis": {"cids": "labdata.pwfield.CidsCompute"}}
```

and run it with the plugin sent to the remote:

```bash
labdata run cids -a <SUBJECT> -s <SESSION> -t <REMOTE> --plugins pwfield -- --diameter 12
labdata run cids -a <SUBJECT> -s <SESSION> -t <REMOTE> --plugins pwfield -- --structure bouton --diameter 4   # axonal boutons
labdata run cids -a <SUBJECT> -s <SESSION> -t <REMOTE> --plugins pwfield -- --help   # the options
```

Each plane runs through `cids.run_cells` (registration, denoising, detection and demixing, extraction, deconvolution and quality) on the GPU when the job has one (`cuda = True`, the remote's `cids` options). Miniscope recordings use the one-photon defaults of cids and two-photon recordings the two-photon ones. `--multisession` segments several sessions together, as with caiman.

| Option | |
|---|---|
| `--structure` | `soma` (default) or `bouton`: axonal boutons, with the bouton defaults of cids (the boutons of an axon share a trace, so correlated components are not merged; no comb test of the footprints). Stored in the parameter set only for boutons |
| `--diameter` | Cell diameter in pixels, or the diameter of a bouton with `--structure bouton`; `-1` (default) measures it on the movie, for somata only. Every size of cids follows from it and the frame rate |
| `--tau` | Decay time of the indicator in seconds; by default fitted to the accepted cells |
| `--channel`, `--reference-channel` | Functional channel, and the channel to register on |
| `--registration-patch`, `--min-pnr`, `--min-corr` | The most used values of `cids.cell_parameters` |
| `--set NAME=VALUE ...` | Any other value of `cids.cell_parameters` (read as JSON), e.g. `--set max_shift=20 bidi=false` |
| `--roi r0 c0 r1 c1` | Crop the frames, as for suite2p and caiman |

What goes where: every cids component is a `ROI` (its footprint), and `Selection` says which passed cids' quality checks. `RawTraces.f_trace` is the demixed trace `C` (as caiman's `C`), `Traces.dff` the dF/F of cids, and `Deconvolved.deconv` its spikes. `MotionCorrection` stores cids' shifts with the sign flipped (the shift applied to register, as for suite2p). `Projection` holds the mean, std, max and lcorr of the first 2000 registered frames of each session, plus cids' `pnr` and `energy` images. The rest of cids' results stay on the scratch disk only with `--keep-files` (`cids view` opens them).

---

## Imaging window

`ImagingWindow` stores the cranial-window geometry for a widefield recording: the fitted circle (`circle_parameters` = `[col, row, radius]` in pixels), the points sampled around it, the window size (mm) and resolution (mm/pixel). Create it interactively in the dashboard **Window mask** tab: click points on the edge of the window and the fitted circle and resolution update as you click; drag a point to move it, right-click to remove it, then **Save to ImagingWindow**.

**`apply_window_mask(image=None)`** builds the circular mask from `circle_parameters` and returns a `float` copy of the input with everything **outside** the window set to `NaN`. When no image is passed it falls back to the mean projection of the session's `WfieldStack` (lowest `wfield_analysis_id`). The spatial axes are auto-detected, so it accepts a single image, a colour image, or a movie:

- `H x W` — a single image
- `H x W x C` (`C` is 3 or 4) — a colour image (mask broadcast over channels)
- `N x H x W` — a movie / channel-first stack (masked per frame)
- `... x H x W` — higher-dim arrays (the last two axes are spatial)

```python
win = ImagingWindow & dict(subject_name='subject001',
                           session_name='2024-01-15', dataset_name='wfield_00')

# Mask the session's own mean projection (no argument needed)
masked = win.apply_window_mask()

# Mask any image in the window's pixel space
stack = (WfieldStack & dict(subject_name='subject001',
                            session_name='2024-01-15', dataset_name='wfield_00',
                            wfield_analysis_id=0)).open()
masked_var = win.apply_window_mask(stack.projections['var'])

# Mask a whole movie (N x H x W) — each frame is masked the same way
masked_movie = win.apply_window_mask(stack[:200])   # shape (200, H, W)

# Pixels outside the window are NaN, so reductions ignore them cleanly
import numpy as np
print('mean inside window:', np.nanmean(masked_var))
trace = np.nanmean(masked_movie, axis=(1, 2))   # per-frame mean over the window

import matplotlib.pyplot as plt
plt.imshow(masked_var)   # the area outside the window is left blank (NaN)
```

| Field | Description |
|---|---|
| `window_size` | Window diameter in mm |
| `resolution` | mm per widefield pixel |
| `points` | Points sampled manually around the window edge |
| `circle_parameters` | `[col, row, radius]` of the fitted circle, in pixels |

---

## Atlas registration

### WidefieldAtlas

Stores a pre-built CCF brain atlas reference. One entry per atlas name; shared across all recordings.

```python
# Load from pre-built wfield files (~/.wfield/)
WidefieldAtlas().from_wfield('dorsal_cortex')

# Or build directly from the Allen SDK (downloads CCF annotation if needed)
WidefieldAtlas().from_allensdk('dorsal_cortex') # this takes time
# Custom region list or resolution:
WidefieldAtlas().from_allensdk('my_atlas', structures=['VISp', 'SSp-bfd', 'AUDp'],
                                resolution=25)
```

Visualise:

```python
atlas = WidefieldAtlas & 'atlas_name="dorsal_cortex"'

import matplotlib.pyplot as plt
fig, ax = plt.subplots()
atlas.plot_atlas(ax=ax, alpha=0.6)          # flat projection with mm extent, bregma at origin
atlas.plot_regions(ax=ax)                   # all region contours
atlas.plot_regions(ax=ax, acronyms=['VISp', 'SSp-bfd', 'RSPv'])  # selected regions only
```

| Field | Description |
|---|---|
| `atlas_name` | Unique identifier, e.g. `'dorsal_cortex'` |
| `ccf_regions` | Region contours as a dict (mm from bregma); reconstruct with `pd.DataFrame(row['ccf_regions'])` |
| `projection` | 2D ndarray — flattened dorsal projection of the annotation volume |
| `brain_outline` | 2D ndarray — brain boundary contour |
| `reference_point` | `[row, col]` of bregma in the atlas projection image (pixels) |
| `resolution` | mm per atlas projection pixel |

---

### WidefieldAtlasTransform

Links a `Widefield` recording to a `WidefieldAtlas` entry with a spatial transform — the widefield session is what gets aligned to the atlas. Keyed on `(subject_name, session_name, dataset_name, atlas_name, atlas_transform_id)`. Supports two registration modes.

**Manual** — specify where bregma is in the widefield image and adjust scale/rotation until the contours align:

```python
WidefieldAtlasTransform.insert1(dict(
    **widefield_key,
    atlas_name='dorsal_cortex',
    atlas_transform_id=0,
    transform_type='manual',
    reference_point=[320, 240],   # bregma [col, row] in widefield pixels
    resolution=0.025,             # mm per widefield pixel
    rotation=5.0,                 # degrees CCW
    scale=1.0,
    ratio=1.0,
))
```

**Landmarks** — match named point pairs between atlas and widefield image; the transform is computed automatically:

```python
import pandas as pd

# atlas landmarks in mm from bregma (x, y)
lm = pd.DataFrame({'x': [-1.5, 0.0,  2.0], 'y': [-2.0, 0.5, -1.0],
                   'name': ['lm0', 'lm1', 'lm2'], 'color': ['k']*3})
# corresponding pixel coordinates in the widefield image (col, row)
lm_match = pd.DataFrame({'x': [150, 320, 480], 'y': [310, 240, 290],
                          'name': ['lm0', 'lm1', 'lm2'], 'color': ['k']*3})

WidefieldAtlasTransform.insert1(dict(
    **widefield_key,
    atlas_name='dorsal_cortex',
    atlas_transform_id=0,
    transform_type='landmarks',
    landmarks=lm.to_dict(orient='list'),
    landmarks_match=lm_match.to_dict(orient='list'),
))
```

Use the resulting transform:

```python
xfm = WidefieldAtlasTransform & widefield_key & 'atlas_name="dorsal_cortex"' & 'atlas_transform_id=0'

M = xfm.get_transform()          # 3×3 ndarray, atlas mm → widefield pixels
regions = xfm.transform_regions() # ccf_regions DataFrame in widefield pixel coordinates

import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ax.imshow(mean_proj, cmap='gray')
xfm.plot_regions(ax=ax)
xfm.plot_regions(ax=ax, acronyms=['VISp', 'RSPv'])
```

The dashboard **Atlas Alignment** tab provides an interactive GUI for both modes, registering the widefield session selected in the Sessions tab (using its `WfieldStack` mean projection or a `WidefieldResponse` map as the backdrop). The alignment runs in the browser, so the atlas follows the mouse: in **Manual** drag (or click) the bregma cross and move the sliders; in **Landmarks** click a point on the image and its match on the atlas, drag points to move them and right-click to remove one. Scroll to zoom and drag to pan in both. **Save** writes the row. The manual mode includes a **Mirror X** toggle for recordings acquired with a flipped (mirror-image) field of view. It needs Streamlit ≥ 1.51.

#### Aligning in napari

`align_atlas_napari` opens the session in napari — the `WfieldStack` mean projections, `WidefieldResponse` projections and `Widefield` projections as layers — with the atlas contours on top, and saves to `WidefieldAtlasTransform`:

```python
# IPython: run %gui qt first to keep the prompt; from a script the call blocks until the window closes
aligner = pwfield.align_atlas_napari(widefield_key)          # loads the latest saved transform, if any
aligner = pwfield.align_atlas_napari(widefield_key, atlas_name='dorsal_cortex', atlas_transform_id=1)
aligner.transform                                            # current 3x3, atlas mm -> widefield px
```

- **manual** — drag the red cross to bregma; resolution, rotation, scale, x/y ratio and mirror are in the dock (sliders follow the mouse; the spin boxes take exact values).
- **landmarks** — drag the yellow pins (wfield's OB / RSP landmarks to start) to where they belong on the image; the atlas follows a least-squares similarity fit, and the dock shows the RMS and worst pin. The points `+` tool adds a pin at the atlas location under it (then drag it), the `x` tool deletes pins.

Switching mode keeps the current alignment. **Save to WidefieldAtlasTransform** writes the `atlas_transform_id` in the dock (`'manual'` or `'landmarks'` row, the same as the dashboard). `napari_alignment.AtlasAligner` does the same for any image without the database.

The dashboard's **Open in napari** button (Atlas Alignment tab) does this for the selected session, atlas and `atlas_transform_id`. napari runs in its own process on the computer running the dashboard, in the dashboard's labdata project, and the tab reloads each transform napari saves. From your own code, `pwfield.napari_alignment.launch_napari_aligner(key, ...)` starts it the same way, without blocking.

| Field | Description |
|---|---|
| `atlas_transform_id` | Integer; allows multiple transforms per recording × atlas pair |
| `transform_type` | `'manual'` or `'landmarks'` |
| `reference_point` | `[col, row]` of bregma in the widefield image (manual path) |
| `resolution` | mm per widefield pixel (manual path) |
| `rotation` | Degrees counter-clockwise (manual path) |
| `scale` | Isotropic scale on top of `1/resolution` (manual path) |
| `ratio` | X/Y aspect ratio correction (manual path) |
| `mirror` | `1` flips the atlas left/right about bregma — for setups where the imaging x-axis is reversed (manual path; default `0`) |
| `landmarks` | Atlas-space landmarks as dict with keys `x`, `y`, `name`, `color` (landmarks path) |
| `landmarks_match` | Corresponding widefield pixel coordinates, same format (landmarks path) |
| `transform_matrix` | Cached 3×3 float64 matrix (atlas mm → widefield px); populated on first `get_transform()` call |

---

## Two-photon registration & cell atlas

Two-photon datasets are tied to the widefield map in two steps: align the 2P field of view to a stored widefield **reference image**, then reuse the widefield's atlas transform to place each segmented cell in Allen CCF coordinates.

### ImagingReference

A reference widefield image for a subject (typically a `WfieldStack` mean projection, or a separately acquired image). One or more per subject, keyed by `ref_num`.

```python
ImagingReference.insert1(dict(
    subject_name='subject001',
    ref_num=0,
    ref_session='2024-01-15',          # widefield session this image comes from
    ref_dataset='wfield_00',
    ref_image=mean_image.astype('uint16'),
))
```

The dashboard **Imaging Reference** tab creates these from any `WfieldStack` mean projection (or a `.tif`/`.mat` file in the session) with the imaging window circle overlaid.

### TwoPhotonReferenceAlignment

Stores the transform mapping a `TwoPhoton` dataset into an `ImagingReference` image. Build it interactively in the **Imaging Reference** tab: pick the reference and a 2P image source — either a raw file from `Dataset.DataFiles` or a **`CellSegmentation` projection** (mean / max / correlation) — then line the 2P image up on the reference and save. The overlay is drawn in the browser, so it follows the mouse: click to centre the 2P image, drag it to move it, drag its round handle to rotate and its square handle to scale, or type the values (rotation, scale, X/Y ratio, transpose, origin). Opacity and a colour mode (widefield green, 2P red) help to judge the fit.

When you reselect a `CellSegmentation` entry that already has a saved alignment, the sliders are repopulated from the stored transform. An optional **FOV offset** accounts for rows/columns dropped at the edge of the segmentation output relative to the raw 2P frame.

```python
align = (TwoPhotonReferenceAlignment
         & dict(subject_name='subject001', ref_num=0)
         & dict(session_name='2024-02-01', dataset_name='twophoton_00'))

# Forward affine for a raw 2P image of width fw, height fh:
M_fwd, transpose, fov_offset = align.get_transform(fw, fh)   # 2P (col,row) → reference px

# Or warp a 2P image (or N x H x W movie) straight into the reference image space.
# It applies the FOV offset, transpose, and affine; outside the FOV is 0.
warped = align.apply_transform(twop_mean)                    # -> reference-image shape
warped_movie = align.apply_transform(twop_movie)             # (N, H, W) warped per frame
warped = align.apply_transform(twop_mean, output_shape=(512, 512))  # custom output size
```

Overlay every aligned 2P dataset's `CellSegmentation` projections back onto a reference image, with a rectangle marking each field of view:

```python
ref = ImagingReference & dict(subject_name='subject001', ref_num=0)

import matplotlib.pyplot as plt
fig, ax = plt.subplots()
ref.overlay_projections_on_reference(ax=ax, proj_name='mean')   # 'mean' | 'max' | 'correlation'
ref.overlay_projections_on_reference(ax=ax, cell_seg_params=2)  # restrict to one segmentation run
```

| Field | Description |
|---|---|
| `rotation` | Rotation applied to the 2P image (degrees) |
| `scale` | 2P-pixel → reference-pixel scale |
| `ratio` | X/Y aspect ratio correction |
| `transpose` | Whether the 2P image is transposed before warping |
| `origin` | `[col, row]` of the 2P centre in reference pixels |
| `fov_offset` | Optional `[row, col]` offset if the segmentation output is cropped |

### CellSegmentationAtlas

A **computed** table that places every `CellSegmentation.ROI` in atlas coordinates and assigns it to a cortical region. It combines three parents: the `CellSegmentation` result, a `TwoPhotonReferenceAlignment` (2P → widefield reference image), and a `WidefieldAtlasTransform` (widefield → atlas). Since the atlas transform is keyed on the widefield session — a *different* session from the 2P data — its session columns are exposed as `ref_session` / `ref_dataset`, and `key_source` constrains them (through the alignment's `ImagingReference`) to the widefield the reference points at.

```python
# Requires an ImagingReference, a saved TwoPhotonReferenceAlignment, and a
# WidefieldAtlasTransform on the reference's widefield session.
CellSegmentationAtlas.populate(display_progress=True)
```

For each ROI the make method computes the centroid in segmentation space, maps it 2P → reference pixels → atlas mm, and tests it against each region's left/right contour with `cv2.pointPolygonTest`:

```python
rois = (CellSegmentationAtlas.ROI
        & dict(subject_name='subject001', session_name='2024-02-01')).fetch(as_dict=True)
rois[0]['atlas_x'], rois[0]['atlas_y']    # ML / AP position, mm from bregma
rois[0]['acronym']                         # Allen region (NULL if outside all regions)
rois[0]['hemisphere']                      # 'left' or 'right'
rois[0]['region_distance']                 # signed distance to region edge, mm (+ inside)
```

| Field | Description |
|---|---|
| `n_rois` | Total ROIs placed (master) |
| `n_in_atlas` | ROIs that landed inside a region (master) |
| `atlas_x` | ML position, mm from bregma (`+` = right) |
| `atlas_y` | AP position, mm from bregma (`+` = posterior) |
| `hemisphere` | `'left'` / `'right'` of the matched region |
| `acronym` | Allen region acronym; `NULL` when outside all regions |
| `region_distance` | Signed distance to the region edge, mm (`+` inside), via `cv2.pointPolygonTest` |

The dashboard **Cell Atlas** tab drives the whole flow: a **Populate** button (showing populated vs. pending counts), multiselects to pick sessions across one or several subjects, and a scatter of ROI positions over the atlas contours — coloured by session, subject, or region, with a per-region count table.

**Changing an alignment or atlas transform after populating.** Its `CellSegmentationAtlas` rows were computed with the old values, so the row cannot simply be replaced (MySQL refuses: *Cannot delete or update a parent row*). Save in the dashboard (and in napari) lists the rows computed from it and, once you confirm, deletes exactly those and saves; then **Populate** again. Rows entered by hand that depend on it (e.g. the alignments of an `ImagingReference`) are never deleted: the save is refused instead. From code:

```python
from pwfield.utils import replace_row, downstream_rows
downstream_rows(pwfield.TwoPhotonReferenceAlignment & key)       # what depends on the row
replace_row(pwfield.TwoPhotonReferenceAlignment, new_row, delete_computed=True)
pwfield.CellSegmentationAtlas.populate()
```

Avoid `(WidefieldAtlasTransform & key).delete()` for this: with DataJoint 0.14.1, a cascading delete through a renamed foreign key (as `CellSegmentationAtlas` uses for the transform) deleted every row of the child table in a test, not only those of the deleted transform. `replace_row` deletes only the rows that reference the old row.

---

## Stimulus responses

### WidefieldResponse

Stores named analysis results tied to a `Widefield` recording — independent of whether a `WfieldStack` was computed. Typical use cases: retinotopy maps, orientation preference maps, dF/F triggered averages.

```python
# Insert an entry with projections (e.g. retinotopy)
WidefieldResponse.insert1(dict(
    **widefield_key,
    stim_name='retinotopy',
))

entry = WidefieldResponse & widefield_key & 'stim_name="retinotopy"'

# Add projections one at a time
entry.save_projection(phase_map,     'phase')
entry.save_projection(magnitude_map, 'magnitude')
entry.save_projection(sign_map,      'sign_map')

# Load them all back
projs = entry.load_projections()   # {'phase': ..., 'magnitude': ..., 'sign_map': ...}
```

Insert with a movie (numpy array or dict of arrays — saved as `.npz` and uploaded automatically):

```python
WidefieldResponse.insert1(
    dict(**widefield_key, stim_name='retinotopy'),
    movie=np.random.rand(100, 256, 256).astype('float32'),   # single array
)

# Or store multiple arrays in one file
WidefieldResponse.insert1(
    dict(**widefield_key, stim_name='retinotopy'),
    movie={'azimuth': azi_movie, 'elevation': elev_movie},
)

# Load back
data = entry.load_movie()   # numpy file (.npz) access fields by key
data['azimuth']
```

To record which `WfieldStack` was used to compute the response, set the optional `wfield_analysis_id` attribute:

```python
WidefieldResponse.insert1(dict(
    **widefield_key,
    stim_name='retinotopy',
    wfield_analysis_id=0,
))
```

Deleting an entry also removes its movie from `AnalysisFile` and S3. Pass `keep_analysis=True` to skip that:

```python
(WidefieldResponse & widefield_key & 'stim_name="retinotopy"').delete()
(WidefieldResponse & widefield_key & 'stim_name="retinotopy"').delete(keep_analysis=True)
```

| Field | Description |
|---|---|
| `stim_name` | Primary key; descriptive name, e.g. `'retinotopy'`, `'orientation'` |
| `wfield_analysis_id` | Optional; records which `WfieldStack` the response was derived from |
| `file_path` / `storage` | Auto-populated from `AnalysisFile` when a movie is provided |

**`WidefieldResponse.Projection`** stores 2D images under arbitrary names:

| Field | Description |
|---|---|
| `proj_name` | Free-form name, e.g. `'phase'`, `'magnitude'`, `'sign_map'`, `'dff'` |
| `proj` | 2D ndarray (any dtype — uint8 RGB images are supported) |

`WidefieldResponse` projections are also available as background images in the dashboard **Atlas Alignment** tab, making it straightforward to overlay atlas regions on retinotopy or other functional maps.

---

## License

This project is licensed under the GNU General Public License v3.0 — see the [LICENSE](LICENSE) file for details.

Joao Couto 2026