"""Align a widefield session to a WidefieldAtlas in napari.

The atlas contours (and, optionally, the atlas areas) are napari layers whose
``affine`` *is* the transform, so moving a point or a slider only changes a 3x3
matrix: the atlas follows the mouse with no redrawing.

Two ways to align, switchable at any time without losing the current alignment:

- **manual** — drag the red cross (bregma) and adjust resolution / rotation /
  scale / x-y ratio / mirror in the dock. Saved as a ``'manual'`` transform.
- **landmarks** — drag the yellow pins to where their atlas location is on the
  image; the atlas follows a least-squares similarity fit. Add pins with the
  points ``+`` tool (a new pin holds the atlas location it was dropped on; then
  drag it to the right place) and delete them with the ``x`` tool. Saved as a
  ``'landmarks'`` transform.

Example (IPython: run ``%gui qt`` first to keep the prompt; from a script the
call blocks until the window is closed)::

    from labdata import *
    aligner = pwfield.align_atlas_napari(dict(subject_name='JC001',
                                              session_name='20240115_120000'))
    aligner.transform        # current 3x3 atlas mm -> widefield px
"""
import numpy as np

__all__ = ['align_atlas_napari', 'launch_napari_aligner', 'AtlasAligner', 'DEFAULT_LANDMARKS']

# Starting pins in landmarks mode (wfield's dorsal-cortex landmarks, mm from bregma;
# y is positive towards posterior).
DEFAULT_LANDMARKS = dict(name=['OB_left', 'OB_center', 'OB_right', 'RSP_base'],
                         x=[-1.95, 0.0, 1.95, 0.0],
                         y=[-3.45, -3.45, -3.45, 3.2])

_SWAP = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]])   # (x, y) <-> (row, col)


def _napari_affine(M):
    """A 3x3 matrix in the (col, row) convention of this package as a napari (row, col) affine."""
    return _SWAP @ np.asarray(M, dtype=float) @ _SWAP


def _as_display_image(img):
    """(image, rgb) for napari: RGB stays RGB, a channel-first stack shows its first channel."""
    img = np.squeeze(np.asarray(img))
    if img.ndim == 3 and img.shape[-1] in (3, 4):
        return img, True
    if img.ndim == 3:
        img = img[0]
    if img.ndim != 2:
        raise ValueError(f'Expected a 2-D image (or H x W x 3 RGB), got shape {img.shape}.')
    return img.astype(np.float32), False


class AtlasAligner:
    """Interactive atlas alignment in napari, independent of the database.

    ``align_atlas_napari`` builds one from a widefield session; use this class
    directly to align any image.

    Parameters
    ----------
    images : dict
        ``{name: image}``; 2-D arrays or H x W x 3 RGB, all on the widefield pixel
        grid. The first is shown, the others are hidden layers.
    atlas : dict
        A ``WidefieldAtlas`` row: ``ccf_regions``, ``projection``,
        ``reference_point`` ([row, col] of bregma in the projection) and
        ``resolution`` (mm per projection pixel).
    initial : dict, optional
        A ``WidefieldAtlasTransform`` row to start from.
    resolution : float
        mm per widefield pixel to start with when ``initial`` has none.
    circle : (xc, yc, r), optional
        ImagingWindow circle to draw.
    on_save : callable, optional
        ``on_save(row, atlas_transform_id) -> message``; ``row`` holds the
        transform columns (see ``row()``). Without it the Save button is hidden.
    atlas_transform_id : int
        Initial value of the id field the Save button writes to.
    existing_ids : sequence of int
        Saved ids, to warn before overwriting one.
    title : str
        Viewer title.
    """

    def __init__(self, images, atlas, initial=None, resolution=0.025, circle=None,
                 on_save=None, atlas_transform_id=0, existing_ids=(), title='Atlas alignment'):
        from .utils import atlas_contours
        self.images = {k: _as_display_image(v) for k, v in images.items()}
        if not self.images:
            raise ValueError('No images to align.')
        self.atlas = atlas
        self.contours = atlas_contours(atlas['ccf_regions'])
        self.circle = None if circle is None else np.asarray(circle, dtype=float).ravel()[:3]
        self.on_save = on_save
        self.atlas_transform_id = int(atlas_transform_id)
        self.existing_ids = set(int(i) for i in existing_ids)
        self.title = title
        self.default_resolution = float(resolution)
        self.initial = initial
        self.viewer = None
        self._busy = False                         # guards programmatic widget/layer updates
        self._adding = False                       # napari is adding a pin
        self._pin_count = 0
        self._last_pins = None
        self._reset_state(initial)

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def _reset_state(self, initial):
        """Mode, manual parameters and pins from a saved row (or defaults)."""
        from .utils import build_atlas_transform, similarity_from_landmarks, atlas_params_from_matrix
        h, w = next(iter(self.images.values()))[0].shape[:2]
        res = self.default_resolution
        self.params = dict(reference_point=[w / 2., h / 2.], resolution=res, rotation=0.,
                           scale=1., ratio=1., mirror=False)
        self.pins = None                           # (names, atlas_xy (N, 2) mm, image_xy (N, 2) px)
        self.mode = 'manual'
        if initial is not None and initial.get('transform_type') == 'manual':
            self.params = dict(
                reference_point=[float(v) for v in np.asarray(initial['reference_point']).ravel()[:2]],
                resolution=float(initial.get('resolution') or res),
                rotation=float(initial.get('rotation') or 0.),
                scale=float(initial.get('scale') or 1.),
                ratio=float(initial.get('ratio') or 1.),
                mirror=bool(initial.get('mirror') or False))
        elif initial is not None and initial.get('transform_type') == 'landmarks':
            lm, lmm = initial['landmarks'], initial['landmarks_match']
            names = [str(n) for n in lm.get('name', [f'lm{i}' for i in range(len(lm['x']))])]
            atlas_xy = np.column_stack([lm['x'], lm['y']]).astype(float)
            image_xy = np.column_stack([lmm['x'], lmm['y']]).astype(float)
            self.pins = (names, atlas_xy, image_xy)
            self.mode = 'landmarks'
            M = similarity_from_landmarks(atlas_xy, image_xy)
            self.params = atlas_params_from_matrix(M, res)
        self.M = (build_atlas_transform(self.params['reference_point'], self.params['resolution'],
                                        self.params['rotation'], self.params['scale'],
                                        self.params['ratio'], self.params['mirror'])
                  if self.mode == 'manual' else similarity_from_landmarks(*self.pins[1:]))

    @property
    def transform(self):
        """Current 3x3 matrix mapping atlas mm to widefield pixels."""
        return self.M.copy()

    def row(self):
        """The ``WidefieldAtlasTransform`` columns for the current alignment (no key)."""
        if self.mode == 'manual':
            p = self.params
            return dict(transform_type='manual',
                        reference_point=[float(v) for v in p['reference_point']],
                        resolution=float(p['resolution']), rotation=float(p['rotation']),
                        scale=float(p['scale']), ratio=float(p['ratio']), mirror=int(p['mirror']))
        names, atlas_xy, image_xy = self._current_pins()
        if len(names) < 2:
            raise ValueError('Need at least 2 landmarks to save a landmarks transform.')
        color = ['k'] * len(names)
        return dict(transform_type='landmarks',
                    landmarks=dict(x=atlas_xy[:, 0].tolist(), y=atlas_xy[:, 1].tolist(),
                                   name=list(names), color=color),
                    landmarks_match=dict(x=image_xy[:, 0].tolist(), y=image_xy[:, 1].tolist(),
                                         name=list(names), color=color))

    # ------------------------------------------------------------------
    # Viewer
    # ------------------------------------------------------------------
    def show(self, viewer=None, block=True):
        """Open the viewer (or add to ``viewer``). ``block`` runs the Qt event loop
        until the window is closed, unless one is already running (IPython ``%gui qt``)."""
        import napari
        self.viewer = viewer if viewer is not None else napari.Viewer(title=self.title)
        self._add_layers()
        self._add_dock()
        self._set_mode(self.mode, initial=True)
        self.viewer.reset_view()
        if block:
            napari.run()
        return self

    def _add_layers(self):
        import pandas as pd
        v = self.viewer
        for i, (name, (img, rgb)) in enumerate(self.images.items()):
            kw = {} if rgb else dict(colormap='gray', contrast_limits=self._clim(img))
            v.add_image(img, name=name, rgb=rgb, visible=(i == 0), **kw)
        h, w = next(iter(self.images.values()))[0].shape[:2]

        # atlas areas (projection labels) and region contours live in atlas space;
        # their affine is the transform
        proj = np.squeeze(np.asarray(self.atlas['projection']))
        self.layer_areas = v.add_labels(proj.astype(np.int32), name='atlas areas', opacity=0.3,
                                        visible=False, affine=_napari_affine(self._atlas_px_transform()))
        px_per_mm = np.sqrt(abs(np.linalg.det(self.M[:2, :2])))
        self.layer_regions = v.add_shapes(
            [c['xy'][:, ::-1] for c in self.contours], shape_type='path', name='atlas regions',
            edge_color='orange', edge_width=1.2 / px_per_mm, face_color='transparent',
            affine=_napari_affine(self.M))
        if self.circle is not None:
            xc, yc, r = self.circle
            v.add_shapes([np.array([[yc - r, xc - r], [yc - r, xc + r],
                                    [yc + r, xc + r], [yc + r, xc - r]])],
                         shape_type='ellipse', name='imaging window', edge_color='cyan',
                         edge_width=max(1., w / 400), face_color='transparent', opacity=0.6)

        size = max(8., max(h, w) / 45)
        rp = self.params['reference_point']
        self.layer_bregma = v.add_points(
            np.array([[rp[1], rp[0]]]), name='bregma', symbol='cross', size=size * 1.5,
            face_color='red', border_color='white', border_width=0.05)
        self.layer_pins = v.add_points(
            np.zeros((0, 2)), name='landmarks', size=size, face_color='yellow',
            border_color='black', border_width=0.15,
            features=pd.DataFrame(dict(name=pd.Series(dtype=str),
                                       atlas_x=pd.Series(dtype=float),
                                       atlas_y=pd.Series(dtype=float))),
            text=dict(string='{name}', color='yellow', size=9, anchor='upper_left'))
        self.layer_pins.feature_defaults = dict(name='', atlas_x=np.nan, atlas_y=np.nan)
        # set_data fires on every step of a drag (events.data only at the end)
        self.layer_bregma.events.set_data.connect(self._on_bregma_moved)
        self.layer_pins.events.set_data.connect(self._on_pins_moved)
        self.layer_pins.events.data.connect(self._on_pins_edited)

    @staticmethod
    def _clim(img):
        lo, hi = np.nanpercentile(img, [1, 99.5])
        return (float(lo), float(hi)) if hi > lo else (float(np.nanmin(img)), float(np.nanmax(img)) + 1)

    def _atlas_px_transform(self):
        """Atlas-projection (col, row) pixels -> atlas mm, as a 3x3."""
        ref_row, ref_col = np.asarray(self.atlas['reference_point'], dtype=float).ravel()[:2]
        res = float(self.atlas['resolution'])
        return np.array([[res, 0., -res * ref_col], [0., res, -res * ref_row], [0., 0., 1.]])

    def _add_dock(self):
        from functools import partial
        from magicgui import widgets as mw
        p = self.params
        self.w_mode = mw.RadioButtons(choices=['manual', 'landmarks'], value=self.mode,
                                      orientation='horizontal', label='mode')
        self.w_x = mw.FloatSpinBox(label='bregma x (px)', min=-1e5, max=1e5, step=0.5,
                                   value=p['reference_point'][0])
        self.w_y = mw.FloatSpinBox(label='bregma y (px)', min=-1e5, max=1e5, step=0.5,
                                   value=p['reference_point'][1])
        self.w_res = mw.FloatSpinBox(label='resolution (mm/px)', min=1e-5, max=10., step=1e-5,
                                     value=p['resolution'])
        self.w_rot = mw.FloatSlider(label='rotation (°)', min=-180., max=180., step=0.1,
                                    value=p['rotation'])
        self.w_scale = mw.FloatSlider(label='scale', min=0.2, max=5., step=0.005, value=p['scale'])
        self.w_ratio = mw.FloatSlider(label='x/y ratio', min=0.5, max=2., step=0.005,
                                      value=p['ratio'])
        self.w_mirror = mw.CheckBox(text='mirror x (reversed setups)', value=p['mirror'])
        manual = dict(x=self.w_x, y=self.w_y, resolution=self.w_res, rotation=self.w_rot,
                      scale=self.w_scale, ratio=self.w_ratio, mirror=self.w_mirror)
        for name, wdg in manual.items():
            wdg.changed.connect(partial(self._on_manual_widget, name))
        self._manual_widgets = list(manual.values())
        self.w_mode.changed.connect(lambda m: self._set_mode(m))
        self.w_help = mw.Label(value='')
        self.w_status = mw.Label(value='')
        self.w_revert = mw.PushButton(text='Revert to loaded')
        self.w_revert.changed.connect(self._revert)
        widgets = [self.w_mode, *self._manual_widgets, self.w_help, self.w_revert]
        if self.on_save is not None:
            self.w_id = mw.SpinBox(label='atlas_transform_id', min=0, max=10 ** 6,
                                   value=self.atlas_transform_id)
            self.w_save = mw.PushButton(text='Save to WidefieldAtlasTransform')
            self.w_save.changed.connect(self._save)
            self.w_id.changed.connect(lambda *_: self._update_status())
            widgets += [self.w_id, self.w_save]
        widgets.append(self.w_status)
        self.dock = mw.Container(widgets=widgets)
        self.viewer.window.add_dock_widget(self.dock, name='Atlas alignment', area='right')

    # ------------------------------------------------------------------
    # Updates
    # ------------------------------------------------------------------
    def _apply(self, M):
        """Show transform M: only the atlas layers' affines change."""
        self.M = np.asarray(M, dtype=float)
        self.layer_regions.affine = _napari_affine(self.M)
        self.layer_areas.affine = _napari_affine(self.M @ self._atlas_px_transform())
        self._update_status()

    def _from_params(self):
        from .utils import build_atlas_transform
        p = self.params
        self._apply(build_atlas_transform(p['reference_point'], p['resolution'], p['rotation'],
                                          p['scale'], p['ratio'], p['mirror']))

    def _set_widgets(self):
        p = self.params
        self._busy = True
        try:
            self.w_x.value, self.w_y.value = p['reference_point']
            self.w_res.value = p['resolution']
            self.w_rot.value = float(np.clip(p['rotation'], -180, 180))
            self.w_scale.value = float(np.clip(p['scale'], self.w_scale.min, self.w_scale.max))
            self.w_ratio.value = float(np.clip(p['ratio'], self.w_ratio.min, self.w_ratio.max))
            self.w_mirror.value = bool(p['mirror'])
        finally:
            self._busy = False

    def _set_bregma_point(self):
        rp = self.params['reference_point']
        self._busy = True
        try:
            self.layer_bregma.data = np.array([[rp[1], rp[0]]])
        finally:
            self._busy = False

    def _on_manual_widget(self, name, value):
        """Only the parameter of the widget that changed is updated, so the rounding of
        the other widgets' displays never leaks into the transform."""
        if self._busy or self.mode != 'manual':
            return
        p = self.params
        if name in ('x', 'y'):
            rp = list(p['reference_point'])
            rp['xy'.index(name)] = float(value)
            p['reference_point'] = rp
            self._set_bregma_point()
        elif name == 'mirror':
            p['mirror'] = bool(value)
        else:
            p[name] = float(value)
        self._from_params()

    def _on_bregma_moved(self, *_):
        if self._busy or self.mode != 'manual':
            return
        data = np.asarray(self.layer_bregma.data)
        if len(data) == 0:                       # deleted: put it back
            self._set_bregma_point()
            return
        if len(data) > 1:                        # added with the + tool: bregma jumps there
            self._busy = True
            try:
                self.layer_bregma.data = data[-1:]
            finally:
                self._busy = False
            data = data[-1:]
        new = [float(data[0, 1]), float(data[0, 0])]
        if np.allclose(new, self.params['reference_point']):
            return
        self.params['reference_point'] = new
        self._busy = True
        try:
            self.w_x.value, self.w_y.value = new
        finally:
            self._busy = False
        self._from_params()

    def _current_pins(self):
        """(names, atlas_xy, image_xy) of the pins that hold an atlas location."""
        f = self.layer_pins.features
        data = np.asarray(self.layer_pins.data, dtype=float).reshape(-1, 2)
        atlas_xy = np.column_stack([f['atlas_x'].to_numpy(float), f['atlas_y'].to_numpy(float)]) \
            if len(f) else np.zeros((0, 2))
        ok = np.all(np.isfinite(atlas_xy), axis=1) if len(atlas_xy) == len(data) else np.zeros(len(data), bool)
        names = [str(n) for n in np.asarray(f['name'])[ok]] if len(f) else []
        return names, atlas_xy[ok], data[ok][:, ::-1]

    def _fit_pins(self):
        from .utils import similarity_from_landmarks
        names, atlas_xy, image_xy = self._current_pins()
        key = (atlas_xy.tobytes(), image_xy.tobytes())
        if key == self._last_pins:
            return
        self._last_pins = key
        if len(names) < 2:
            self._update_status()
            return
        try:
            M = similarity_from_landmarks(atlas_xy, image_xy)
        except ValueError:
            self._update_status()
            return
        self._apply(M)

    def _on_pins_moved(self, *_):
        if not (self._busy or self._adding) and self.mode == 'landmarks':
            self._fit_pins()

    def _on_pins_edited(self, event):
        """A pin added with the + tool holds the atlas location under it (current transform).

        napari fills a new point's features from the selected point, so fitting is
        suspended from 'adding' to 'added' while the new pin carries borrowed values."""
        action = getattr(event, 'action', None)
        if self._busy or action not in ('adding', 'added'):
            return
        if action == 'adding':
            self._adding = True
            return
        self._adding = False
        from .utils import inverse_transform_coordinates
        n = len(self.layer_pins.data)
        idx = sorted({int(i) % n for i in event.data_indices})
        f = self.layer_pins.features.copy()
        yx = np.asarray(self.layer_pins.data)[idx]
        atlas_xy = inverse_transform_coordinates(yx[:, ::-1], self.M)
        for k, i in enumerate(idx):
            self._pin_count += 1
            f.loc[f.index[i], ['name', 'atlas_x', 'atlas_y']] = [f'pin{self._pin_count}', *atlas_xy[k]]
        self._busy = True
        try:
            self.layer_pins.features = f
        finally:
            self._busy = False
        self._fit_pins()

    def _set_pins(self, names, atlas_xy, image_xy):
        import pandas as pd
        self._busy = True
        try:
            self.layer_pins.data = np.asarray(image_xy, dtype=float).reshape(-1, 2)[:, ::-1]
            self.layer_pins.features = pd.DataFrame(dict(
                name=list(names), atlas_x=np.asarray(atlas_xy, float)[:, 0],
                atlas_y=np.asarray(atlas_xy, float)[:, 1]))
        finally:
            self._busy = False
        self._last_pins = None

    def _set_mode(self, mode, initial=False):
        from .utils import transform_coordinates, atlas_params_from_matrix
        layers = self.viewer.layers
        if mode not in ('manual', 'landmarks') or not (
                self.layer_bregma in layers and self.layer_pins in layers):
            return                               # e.g. the dock emitting while the viewer closes
        if mode == 'landmarks' and not initial and self.params['mirror']:
            self.w_status.value = ('Landmark transforms cannot mirror the atlas: '
                                  'keep mirrored setups in manual mode.')
            self._busy = True
            try:
                self.w_mode.value = 'manual'
            finally:
                self._busy = False
            return
        if self._busy and not initial:
            return
        self.mode = mode
        if mode == 'landmarks':
            if initial and self.pins is not None:
                self._set_pins(*self.pins)
            else:
                # keep the current alignment: the pins start where the atlas puts them
                if len(self.layer_pins.data):
                    names, atlas_xy, _ = self._current_pins()
                elif self.pins is not None:
                    names, atlas_xy = self.pins[0], self.pins[1]
                else:
                    names = DEFAULT_LANDMARKS['name']
                    atlas_xy = np.column_stack([DEFAULT_LANDMARKS['x'], DEFAULT_LANDMARKS['y']])
                self._set_pins(names, atlas_xy, transform_coordinates(atlas_xy, self.M))
            self.layer_pins.visible, self.layer_bregma.visible = True, False
            self.viewer.layers.selection.active = self.layer_pins
            self.layer_pins.mode = 'select'
            self._fit_pins()
        else:
            if not initial:
                # keep the current alignment: express it as manual parameters
                self.params = atlas_params_from_matrix(self.M, self.params['resolution'])
                self._set_widgets()
            self._set_bregma_point()
            self.layer_pins.visible, self.layer_bregma.visible = False, True
            self.viewer.layers.selection.active = self.layer_bregma
            self.layer_bregma.mode = 'select'
            self._from_params()
        for wdg in self._manual_widgets:
            wdg.enabled = mode == 'manual'
        if self.w_mode.value != mode:
            self._busy = True
            try:
                self.w_mode.value = mode
            finally:
                self._busy = False
        self.w_help.value = (
            'Drag the red cross to bregma; tune the sliders.\n'
            'The spin boxes take exact values (scroll or type).'
            if mode == 'manual' else
            'Drag each pin to where its atlas point is.\n'
            '+ tool adds a pin at the atlas point under it,\n'
            'then drag it; x tool deletes the selected pins.')
        self._update_status()

    def _revert(self, *_):
        self._reset_state(self.initial)
        self.layer_pins.data = np.zeros((0, 2))
        self._set_widgets()
        self._set_mode(self.mode, initial=True)
        if self.mode == 'manual':
            self._set_bregma_point()

    def _update_status(self):
        from .utils import transform_coordinates
        lines = []
        A = self.M[:2, :2]
        px_per_mm = np.sqrt(abs(np.linalg.det(A)))
        bregma = self.M[:2, 2]
        rot = np.degrees(np.arctan2(-A[0, 1], A[1, 1]))
        lines.append(f'bregma ({bregma[0]:.1f}, {bregma[1]:.1f}) px · {px_per_mm:.1f} px/mm '
                     f'({1 / px_per_mm:.5f} mm/px) · {rot:.1f}°')
        if self.mode == 'landmarks':
            names, atlas_xy, image_xy = self._current_pins()
            if len(names) >= 2:
                res = np.linalg.norm(transform_coordinates(atlas_xy, self.M) - image_xy, axis=1)
                worst = names[int(res.argmax())]
                lines.append(f'{len(names)} pins · RMS {np.sqrt(np.mean(res ** 2)):.1f} px · '
                             f'worst {worst} {res.max():.1f} px')
            else:
                lines.append(f'{len(names)} pin(s): need 2 to fit')
        if self.on_save is not None and hasattr(self, 'w_id'):
            tid = int(self.w_id.value)
            lines.append(f'Save {"overwrites" if tid in self.existing_ids else "creates"} '
                         f'atlas_transform_id {tid}')
        self.w_status.value = '\n'.join(lines)

    def _save(self, *_):
        try:
            row = self.row()
            tid = int(self.w_id.value)
            msg = self.on_save(row, tid) or f'Saved atlas_transform_id {tid}.'
            self.existing_ids.add(tid)
            self._update_status()
            self.w_status.value = msg + '\n' + self.w_status.value
            self.viewer.status = msg
        except Exception as exc:                 # keep the window usable on a failed insert
            self.w_status.value = f'Not saved: {exc}'


def align_atlas_napari(key, atlas_name=None, atlas_transform_id=None, images=None,
                       viewer=None, block=True, on_saved=None):
    """Align a widefield session to a WidefieldAtlas in napari and save it.

    Opens the session's images with the atlas on top; drag bregma or landmark
    pins and the atlas follows. *Save* inserts (replaces) the
    ``WidefieldAtlasTransform`` row with the id in the dock.

    Parameters
    ----------
    key : dict or query
        Restricts ``Widefield`` to one dataset (subject_name, session_name,
        dataset_name; extra fields are ignored).
    atlas_name : str, optional
        Defaults to the atlas of the session's latest transform, else the first
        ``WidefieldAtlas``.
    atlas_transform_id : int, optional
        Transform to load and save to. Defaults to the latest saved one (or 0).
    images : dict, optional
        ``{name: image}`` to align instead of the stored ones. By default: the
        WfieldStack mean projections, the WidefieldResponse projections (e.g.
        retinotopy) and the Widefield projections of the dataset, each a layer.
    viewer : napari.Viewer, optional
        Add to this viewer instead of opening one.
    block : bool
        Run the Qt event loop until the window closes (returns at once under
        IPython ``%gui qt``).
    on_saved : callable, optional
        Called with the inserted ``WidefieldAtlasTransform`` row (a dict) after
        each save.

    Returns
    -------
    AtlasAligner
        ``.transform`` is the current atlas mm -> px matrix, ``.row()`` the
        columns that Save writes.
    """
    from .pluginschema import (Widefield, WidefieldAtlas, WidefieldAtlasTransform,
                               WfieldStack, WidefieldResponse, ImagingWindow)
    datasets = (Widefield & key).fetch('KEY')
    if len(datasets) != 1:
        raise ValueError(f'key must select one Widefield dataset, got {len(datasets)}: '
                         f'{datasets[:5]}{" ..." if len(datasets) > 5 else ""}')
    wkey = {k: datasets[0][k] for k in ('subject_name', 'session_name', 'dataset_name')}

    atlases = sorted(WidefieldAtlas().fetch('atlas_name'))
    if not atlases:
        raise ValueError('No WidefieldAtlas: create one with WidefieldAtlas().from_wfield(name).')
    session_transforms = (WidefieldAtlasTransform & wkey).fetch(
        'atlas_name', 'atlas_transform_id', as_dict=True)
    if atlas_name is None:
        atlas_name = (max(session_transforms, key=lambda r: r['atlas_transform_id'])['atlas_name']
                      if session_transforms else atlases[0])
    if atlas_name not in atlases:
        raise ValueError(f'Unknown atlas {atlas_name!r}; available: {atlases}')
    atlas = (WidefieldAtlas & dict(atlas_name=atlas_name)).fetch1()

    existing = {r['atlas_transform_id']: r for r in (WidefieldAtlasTransform & wkey & dict(
        atlas_name=atlas_name)).fetch(as_dict=True)}
    if atlas_transform_id is None:
        atlas_transform_id = max(existing) if existing else 0
    initial = existing.get(int(atlas_transform_id))

    if images is None:
        images = {}
        for aid, mp in zip(*(WfieldStack & wkey).fetch('wfield_analysis_id', 'mean_proj')):
            images[f'mean_proj (wfield_analysis_id {aid})'] = mp
        for r in (WidefieldResponse.Projection & wkey).fetch('stim_name', 'proj_name', 'proj',
                                                             as_dict=True):
            images[f"{r['stim_name']} / {r['proj_name']}"] = r['proj']
        for name, proj in zip(*(Widefield.Projection & wkey).fetch('proj_name', 'proj')):
            images[f'Widefield {name}'] = proj
        if not images:
            raise ValueError(f'No image for {wkey}: run WfieldStack or pass images=.')

    # the ImagingWindow of this dataset gives the starting resolution and the window outline
    windows = (ImagingWindow & wkey).fetch(as_dict=True)
    window = windows[0] if windows else {}
    resolution = float(window.get('resolution') or 0.025)
    circle = window.get('circle_parameters')

    def on_save(row, tid):
        full = dict(**wkey, atlas_name=atlas_name, atlas_transform_id=int(tid), **row)
        deleted = _save_replacing(WidefieldAtlasTransform, full)
        if on_saved is not None:
            on_saved(full)
        msg = (f"Saved {row['transform_type']} transform {wkey['session_name']} / "
               f"{wkey['dataset_name']} / {atlas_name} id {tid}.")
        if deleted:
            msg += (' Deleted ' + ', '.join(f"{d['n']} {d['table']}" for d in deleted) +
                    ' computed with the old transform: populate them again.')
        return msg

    title = f"Atlas alignment — {wkey['subject_name']} {wkey['session_name']} {wkey['dataset_name']}"
    aligner = AtlasAligner(images, atlas, initial=initial, resolution=resolution, circle=circle,
                           on_save=on_save, atlas_transform_id=int(atlas_transform_id),
                           existing_ids=existing.keys(), title=title)
    return aligner.show(viewer=viewer, block=block)


def _ask(question):
    """Yes/No dialog."""
    from qtpy.QtWidgets import QMessageBox
    answer = QMessageBox.question(None, 'Atlas alignment', question)
    return answer == QMessageBox.StandardButton.Yes


def _save_replacing(table, row, ask=None):
    """Save ``row`` with :func:`~.utils.replace_row`. If rows were computed from the
    row it replaces, ask (``ask(question) -> bool``, default a dialog) before
    deleting them; rows entered by hand block the save. Returns the deleted rows."""
    from .utils import replace_row, DependentRowsError
    try:
        return replace_row(table, row)
    except DependentRowsError as err:
        if err.manual:
            raise
        question = (f'{err}.\n\nThey were computed with the old values and would be out of '
                    f'date. Delete these {err.n_computed} rows and save? Populate them again '
                    'afterwards (CellSegmentationAtlas: Populate in the Cell Atlas tab).')
        if not (ask or _ask)(question):
            raise
        return replace_row(table, row, delete_computed=True)


# ----------------------------------------------------------------------
# Running the aligner in its own process (the dashboard cannot run Qt)
# ----------------------------------------------------------------------
SAVED_MARK = 'WFIELD_ATLAS_SAVED'     # log line prefix written on each save, then JSON

# Runs in the child: load the plugin the way labdata does (by name, from its folder),
# open the aligner and report each save on stdout.
_CHILD = """
import json, sys
a = json.loads(sys.argv[1])
from importlib import import_module
from labdata.utils import plugin_lazy_import
plugin_lazy_import(a['plugin'], a['path'])
na = import_module(a['plugin'] + '.napari_alignment')
print('Opening napari for', a['key'], a['atlas_name'], a['atlas_transform_id'], flush=True)
def saved(row):
    keep = ('subject_name', 'session_name', 'dataset_name', 'atlas_name',
            'atlas_transform_id', 'transform_type')
    print(a['mark'], json.dumps({k: row[k] for k in keep}, default=str), flush=True)
na.align_atlas_napari(a['key'], atlas_name=a['atlas_name'],
                      atlas_transform_id=a['atlas_transform_id'], on_saved=saved)
print('napari closed', flush=True)
"""


def _plugin_location():
    """(module name, folder) of the plugin package this module belongs to."""
    import os
    return __name__.rpartition('.')[0], os.path.dirname(os.path.abspath(__file__))


def launch_napari_aligner(key, atlas_name=None, atlas_transform_id=None, project=None,
                          log_path=None):
    """Run :func:`align_atlas_napari` in a new Python process and return at once.

    For callers that cannot run a Qt event loop themselves, such as the
    dashboard (Streamlit runs pages in a worker thread). The window opens on
    the computer running this code. The child loads this plugin from its folder,
    under the labdata ``project`` (the database the caller uses), and keeps
    running if the caller exits.

    Parameters
    ----------
    key : dict
        subject_name, session_name and dataset_name of the dataset.
    atlas_name, atlas_transform_id
        As in :func:`align_atlas_napari`.
    project : str, optional
        labdata project (``LABDATA_DATABASE_PROJECT``); default: the preference file's.
    log_path : str, optional
        File for the child's output; default: a new temporary file. Each save
        writes a line ``SAVED_MARK {json}`` with the key, atlas, id and type.

    Returns
    -------
    (subprocess.Popen, str)
        The process and the log path.
    """
    import json
    import os
    import subprocess
    import sys
    import tempfile
    plugin, path = _plugin_location()
    args = dict(plugin=plugin, path=path, mark=SAVED_MARK,
                key={k: key[k] for k in ('subject_name', 'session_name', 'dataset_name')},
                atlas_name=atlas_name,
                atlas_transform_id=None if atlas_transform_id is None else int(atlas_transform_id))
    if log_path is None:
        fd, log_path = tempfile.mkstemp(prefix='wfield_napari_', suffix='.log')
        os.close(fd)
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    if project:
        env['LABDATA_DATABASE_PROJECT'] = str(project)
    with open(log_path, 'w') as log:
        proc = subprocess.Popen([sys.executable, '-c', _CHILD, json.dumps(args)],
                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=env, start_new_session=True)
    return proc, log_path
