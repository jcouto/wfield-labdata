import numpy as np
import pandas as pd
import streamlit as st

from .common import (_altair_image, _to_base64,
                     _tab_cache_factory, _refresh_button, _save_button)
from .image_canvas import display_rgb as _display_rgb, jpeg_url, image_url as _canvas_image_url

# ---------------------------------------------------------------------------
# Static overlays (Infer view): cv2 drawing on a uint8 copy of the image, sent
# as JPEG. Manual and Landmarks alignment run in the browser (image_canvas.py).
# ---------------------------------------------------------------------------

_CONTOUR_RGB = (255, 165, 0)        # atlas contours
_MAX_DISPLAY = 900                  # longest side of the static overlays


@st.cache_resource(show_spinner=False, max_entries=8)
def _contours_mm(atlas_name, _ccf_regions):
    """Atlas region contours as (N, 2) mm arrays, parsed once per atlas."""
    from ..utils import atlas_contours
    return [c['xy'] for c in atlas_contours(_ccf_regions)]


def _draw(rgb, contours, M, color=_CONTOUR_RGB):
    """Atlas contours (mm, mapped by the 3x3 ``M``) drawn on a copy of ``rgb``."""
    import cv2
    out = rgb.copy()
    lw = max(1, int(round(max(out.shape[:2]) / 600)))
    M = np.asarray(M, dtype=float)
    A, t = M[:2, :2], M[:2, 2]
    # shift=2: quarter-pixel vertex precision
    polys = [np.round((c @ A.T + t) * 4).astype(np.int32) for c in contours]
    cv2.polylines(out, polys, False, color, lw, cv2.LINE_AA, shift=2)
    return out


@st.cache_resource(show_spinner=False, max_entries=8)
def _contours_payload(atlas_name, _contours):
    from .image_canvas import contours_payload
    return contours_payload(_contours)


def _render_atlas_overlay(image, contours, M):
    """Data URL of ``image`` with the atlas contours mapped by ``M``."""
    return jpeg_url(_draw(_display_rgb(image), contours, M), _MAX_DISPLAY)


@st.fragment
def _atlas_alignment_tab(schema, WfieldParameters, WfieldStack):
    from ..pluginschema import WidefieldAtlas, WidefieldAtlasTransform, WidefieldResponse

    sel_key = st.session_state.get('wf_selected_key')
    if not sel_key:
        st.info('Select a session in the Sessions & Parameters tab first.')
        return

    subject_name = sel_key['subject_name']
    session_name = sel_key['session_name']
    dataset_name = sel_key['dataset_name']
    cache = _tab_cache_factory('refresh_atlas')
    _refresh_button('refresh_atlas')

    @cache
    def get_atlases():
        return list((WidefieldAtlas()).fetch('atlas_name'))

    @cache
    def get_stack_ids_at(subject_name, session_name, dataset_name):
        return list((WfieldStack & dict(subject_name=subject_name,
                                        session_name=session_name,
                                        dataset_name=dataset_name)
                     ).fetch('wfield_analysis_id'))

    @cache
    def get_mean_proj_at(subject_name, session_name, dataset_name, analysis_id):
        key = dict(subject_name=subject_name, session_name=session_name,
                   dataset_name=dataset_name, wfield_analysis_id=analysis_id)
        mp = np.squeeze((WfieldStack & key).fetch1('mean_proj'))
        return (mp[0] if mp.ndim == 3 else mp).astype(np.float32)

    @cache
    def get_response_projections(subject_name, session_name, dataset_name):
        key = dict(subject_name=subject_name, session_name=session_name,
                   dataset_name=dataset_name)
        rows = (WidefieldResponse.Projection & key).fetch(
            'stim_name', 'proj_name', as_dict=True)
        return [(r['stim_name'], r['proj_name']) for r in rows]

    @cache
    def get_response_proj_image(subject_name, session_name, dataset_name,
                                response_name, proj_name):
        key = dict(subject_name=subject_name, session_name=session_name,
                   dataset_name=dataset_name, stim_name=response_name,
                   proj_name=proj_name)
        arr = np.squeeze(np.asarray((WidefieldResponse.Projection & key).fetch1('proj')))
        return arr  # preserve original dtype (uint8 RGB or float)

    @cache
    def get_atlas_row(atlas_name):
        return (WidefieldAtlas & dict(atlas_name=atlas_name)).fetch1()

    @cache
    def get_existing_transforms(subject_name, session_name, dataset_name, atlas_name):
        return (WidefieldAtlasTransform & dict(
            subject_name=subject_name, session_name=session_name,
            dataset_name=dataset_name, atlas_name=atlas_name,
        )).fetch(as_dict=True)

    @cache
    def get_subject_transforms(subject_name, atlas_name):
        """Every transform of this subject for the atlas (candidates to infer from)."""
        rows = (WidefieldAtlasTransform & dict(subject_name=subject_name,
                                               atlas_name=atlas_name)).fetch(
            'session_name', 'dataset_name', 'atlas_transform_id', 'transform_type',
            'resolution', 'rotation', as_dict=True)
        return sorted(rows, key=lambda r: (r['session_name'], r['dataset_name'],
                                           r['atlas_transform_id']))

    @cache
    def get_imaging_window(subject_name, session_name, dataset_name):
        from ..pluginschema import ImagingWindow
        rows = (ImagingWindow & dict(subject_name=subject_name,
                                     session_name=session_name,
                                     dataset_name=dataset_name)).fetch(as_dict=True)
        return rows[0] if rows else None

    atlas_names = get_atlases()
    if not atlas_names:
        st.warning('No WidefieldAtlas entries. '
                   'Create one with `WidefieldAtlas().from_wfield(name)` '
                   'or `.from_allensdk(name)`.')
        return

    stack_ids = get_stack_ids_at(subject_name, session_name, dataset_name)

    hc1, hc2, hc3 = st.columns(3)
    atlas_name   = hc1.selectbox('Atlas', atlas_names, key='at_atlas')
    analysis_id  = hc2.selectbox('WfieldStack', stack_ids if stack_ids else ['—'],
                                  disabled=not stack_ids, key='at_aid')
    existing     = get_existing_transforms(subject_name, session_name, dataset_name, atlas_name)
    # Default to the latest saved transform so its parameters load on open;
    # bump the number to create a new one.
    default_id   = max((r['atlas_transform_id'] for r in existing), default=0) if existing else 0
    transform_id = int(hc3.number_input('atlas_transform_id', value=default_id,
                                         step=1, min_value=0, key='at_tid'))
    if existing:
        disp_cols = [k for k in existing[0]
                     if k not in ('landmarks', 'landmarks_match',
                                  'transform_matrix', 'transform_matrix_inverse')]
        with st.expander(f'{len(existing)} existing transform(s)'):
            st.dataframe(pd.DataFrame(existing)[disp_cols], hide_index=True)
    _napari_launcher(schema, sel_key, atlas_name, transform_id,
                     clear_caches=lambda: (get_existing_transforms.clear(),
                                           get_subject_transforms.clear()))

    # Reference image: mean_proj (if stack available) or any WidefieldResponse projection
    _DEFAULT_IMG = 'mean_proj (WfieldStack)'
    response_projs = get_response_projections(subject_name, session_name, dataset_name)
    img_options = ([_DEFAULT_IMG] if stack_ids else []) + [
        f'{rn} → {pn}' for rn, pn in response_projs]
    if not img_options:
        st.info('No reference image available. Run a WfieldStack analysis or add a '
                'WidefieldResponse projection first.')
        return
    sel_img = st.selectbox('Reference image', img_options, key='at_ref_img',
                            help='Use a WidefieldResponse projection (e.g. retinotopy phase map) '
                                 'as the background for atlas alignment.')

    with st.spinner('Loading…'):
        if sel_img == _DEFAULT_IMG:
            ref_image = get_mean_proj_at(subject_name, session_name, dataset_name,
                                         int(analysis_id))
        else:
            rn, pn = response_projs[img_options.index(sel_img) - (1 if stack_ids else 0)]
            ref_image = get_response_proj_image(subject_name, session_name, dataset_name,
                                                rn, pn)
        atlas_row      = get_atlas_row(atlas_name)
        imaging_window = get_imaging_window(subject_name, session_name, dataset_name)
    contours = _contours_mm(atlas_name, atlas_row['ccf_regions'])

    # Segmented control instead of st.tabs so only the active method's body runs
    # on each rerun (both render full-size image charts).
    views = {
        'Manual': lambda: _atlas_manual_subtab(
            sel_key, atlas_name, transform_id, ref_image, contours, imaging_window,
            WidefieldAtlasTransform, get_existing_transforms),
        'Landmarks': lambda: _atlas_landmarks_subtab(
            sel_key, atlas_name, transform_id, ref_image, atlas_row, contours,
            WidefieldAtlasTransform, get_existing_transforms),
        'Infer from existing': lambda: _atlas_infer_subtab(
            sel_key, atlas_name, transform_id, ref_image, contours, imaging_window,
            stack_ids, analysis_id, WidefieldAtlasTransform,
            get_existing_transforms, get_subject_transforms, get_mean_proj_at),
    }
    default = 'Manual'
    # The view is seeded through session state (not `default=`) so another view can
    # switch it: a widget's state can only be set before the widget is drawn.
    if 'at_active_view_next' in st.session_state:
        st.session_state['at_active_view'] = st.session_state.pop('at_active_view_next')
    st.session_state.setdefault('at_active_view', default)
    active = st.segmented_control('method', list(views), selection_mode='single',
                                  key='at_active_view', label_visibility='collapsed')
    views.get(active, views[default])()   # segmented_control can return None


def _napari_unavailable():
    """Why napari cannot open from this dashboard, or None."""
    import importlib.util
    import os
    import sys
    if importlib.util.find_spec('napari') is None:
        return ('napari is not installed in the Python running the dashboard '
                '(`pip install "napari[all]"`).')
    if sys.platform.startswith('linux') and not (os.environ.get('DISPLAY')
                                                 or os.environ.get('WAYLAND_DISPLAY')):
        return 'The computer running the dashboard has no display (DISPLAY is not set).'
    return None


def _napari_saves(log_path):
    """Rows reported by a napari process launched from here (one per save)."""
    import json
    from ..napari_alignment import SAVED_MARK
    try:
        with open(log_path) as f:
            return [json.loads(line[len(SAVED_MARK):]) for line in f
                    if line.startswith(SAVED_MARK)]
    except (OSError, ValueError):
        return []


def _log_tail(log_path, n=30):
    try:
        with open(log_path) as f:
            return ''.join(f.readlines()[-n:])
    except OSError:
        return ''


def _napari_launcher(schema, sel_key, atlas_name, transform_id, clear_caches):
    """'Open in napari' button: runs the napari aligner for this session in its own
    process (on the computer running the dashboard; Streamlit cannot run Qt) and
    reloads this tab whenever napari saves."""
    import os
    import socket
    from .. import napari_alignment

    run = st.session_state.get('at_napari')
    running = run is not None and run['proc'].poll() is None
    reason = _napari_unavailable()
    project = getattr(schema, 'schema_project', None)          # the database the dashboard uses
    plugin = napari_alignment.__name__.rpartition('.')[0]       # e.g. pwfield
    host = socket.gethostname()
    this = (f"{sel_key['subject_name']} / {sel_key['session_name']} / "
            f"{sel_key['dataset_name']}, {atlas_name} id {transform_id}")

    row = st.container(horizontal=True, vertical_alignment='center')
    if running:
        tip = f"napari is already open for {run['label']}; close that window first."
    else:
        tip = reason or (f'Opens {this} in napari on {host}: drag bregma or landmark pins '
                         'and the atlas follows. Save there writes WidefieldAtlasTransform '
                         'and this page reloads it.')

    def launch():      # a callback runs before the page, so the button draws disabled at once
        old = st.session_state.get('at_napari')
        if old is not None and old['proc'].poll() is not None:     # its window was closed
            try:
                os.remove(old['log'])
            except OSError:
                pass
        proc, log = napari_alignment.launch_napari_aligner(
            sel_key, atlas_name=atlas_name, atlas_transform_id=transform_id, project=project)
        st.session_state['at_napari'] = dict(proc=proc, log=log, saves=0, label=this)

    row.button('Open in napari', icon=':material/open_in_new:', key='at_napari_open',
               disabled=bool(reason) or running, help=tip, on_click=launch)
    with row.popover('From Python', icon=':material/code:'):
        st.code((f"import os\nos.environ['LABDATA_DATABASE_PROJECT'] = {project!r}\n"
                 if project else '') +
                'from labdata import *\n'
                f'{plugin}.align_atlas_napari(\n'
                f"    dict(subject_name={sel_key['subject_name']!r}, "
                f"session_name={sel_key['session_name']!r},\n"
                f"         dataset_name={sel_key['dataset_name']!r}),\n"
                f'    atlas_name={atlas_name!r}, atlas_transform_id={transform_id})',
                language='python')
        st.caption('For a napari window on another computer: run it in IPython '
                   '(after `%gui qt`) or a script there, then press ↻ Refresh here.')

    remote = getattr(st.context, 'ip_address', None)   # None for a browser on this computer

    # Polls the napari process every 2 s while it is open (only this fragment reruns).
    @st.fragment(run_every=2 if running else None)
    def status():
        if run is None:
            if reason:
                st.caption(reason)
            elif remote:
                st.caption(f'The napari window opens on {host}, the computer running the '
                           'dashboard.')
            return
        saves = _napari_saves(run['log'])
        if len(saves) > run['saves']:            # napari saved: reload what it wrote
            run['saves'] = len(saves)
            saved = saves[-1]
            clear_caches()
            scope = _manual_scope(saved, saved['atlas_name'], saved['atlas_transform_id'])
            st.session_state.pop(f'at_m_{scope}_p', None)        # views re-read the row
            st.session_state.pop(f'at_l_{scope}_pairs', None)
            if scope == _manual_scope(sel_key, atlas_name, transform_id):
                st.session_state['at_active_view_next'] = (
                    'Landmarks' if saved['transform_type'] == 'landmarks' else 'Manual')
            st.rerun()
        code = run['proc'].poll()
        last = ''
        if saves:
            tid = saves[-1]['atlas_transform_id']
            last = f" Last save: {saves[-1]['transform_type']} id {tid}"
            if _manual_scope(saves[-1], saves[-1]['atlas_name'], tid) != \
                    _manual_scope(sel_key, atlas_name, transform_id):
                last += ' (select it above to see it here)'
            last += '.'
        if code is None:
            st.caption(f"napari is open for {run['label']} (on {host}; the window may be behind "
                       f"this one). Save in its dock and this page loads it.{last}")
            return
        if code == 0:
            st.caption(f"napari closed{'' if saves else ' without saving'}.{last}")
        else:
            st.error(f"napari stopped with an error (exit code {code}).{last}")
            with st.expander('napari output'):
                st.code(_log_tail(run['log']), language=None)
        if running:                              # stop polling
            st.rerun()

    status()          # below the buttons, so a long message never squeezes them


def _manual_scope(sel_key, atlas_name, transform_id):
    return (f"{sel_key['subject_name']}|{sel_key['session_name']}|{sel_key['dataset_name']}"
            f"|{atlas_name}|{transform_id}")


def _set_manual_params(scope, **params):
    """Push manual parameters for a scope (e.g. from the Infer view); the canvas
    takes them because the revision changes."""
    base = f'at_m_{scope}'
    st.session_state[f'{base}_p'] = dict(params)
    st.session_state[f'{base}_rev'] = st.session_state.get(f'{base}_rev', 0) + 1


def _canvas_unavailable():
    st.warning('The interactive alignment needs Streamlit ≥ 1.51 (`st.components.v2`). '
               'Upgrade Streamlit, or align in napari (see above).')


def _atlas_manual_subtab(sel_key, atlas_name, transform_id, mean_proj, contours,
                         imaging_window, WidefieldAtlasTransform, get_existing_transforms):
    from . import image_canvas
    if not image_canvas.available():
        _canvas_unavailable()
        return
    subject_name = sel_key['subject_name']
    session_name = sel_key['session_name']
    dataset_name = sel_key['dataset_name']
    img_h, img_w = mean_proj.shape[:2]
    # transform_id is part of the scope so picking a saved transform reloads its parameters
    scope = _manual_scope(sel_key, atlas_name, transform_id)
    base = f'at_m_{scope}'

    # Default resolution: from ImagingWindow if available, else 0.025
    iw_res = float(imaging_window['resolution']) if (
        imaging_window and imaging_window.get('resolution') is not None) else 0.025
    iw_circle = (np.asarray(imaging_window['circle_parameters']).ravel()
                 if imaging_window and imaging_window.get('circle_parameters') is not None
                 else None)

    # Parameters live in a plain session dict (the browser owns them while editing;
    # bumping the revision pushes new values to it).
    p_key, rev_key = f'{base}_p', f'{base}_rev'
    if p_key not in st.session_state:
        saved = next((r for r in get_existing_transforms(
                          subject_name, session_name, dataset_name, atlas_name)
                      if r['atlas_transform_id'] == transform_id
                      and r['transform_type'] == 'manual'), None)
        p = dict(rx=img_w / 2., ry=img_h / 2., rot=0., scale=1., ratio=1., res=iw_res,
                 mirror=False)
        if saved:
            rp = np.asarray(saved['reference_point']).ravel()
            p.update(rx=float(rp[0]), ry=float(rp[1]),
                     rot=float(saved.get('rotation') or 0.),
                     scale=float(saved.get('scale') or 1.),
                     ratio=float(saved.get('ratio') or 1.),
                     res=float(saved.get('resolution') or iw_res),
                     mirror=bool(saved.get('mirror') or False))
        st.session_state[p_key] = p
        st.session_state[rev_key] = st.session_state.get(rev_key, 0) + 1
    p = st.session_state[p_key]

    committed = image_canvas.manual_canvas(
        key=f'{base}_canvas', image_url=_canvas_image_url(mean_proj), img_w=img_w, img_h=img_h,
        contours=_contours_payload(atlas_name, contours), params=p,
        rev=st.session_state[rev_key], circle=iw_circle)
    if committed:
        p.update({k: committed[k] for k in p if committed.get(k) is not None})

    def manual_row():
        return dict(**sel_key, atlas_name=atlas_name, atlas_transform_id=transform_id,
                    transform_type='manual',
                    reference_point=[float(p['rx']), float(p['ry'])],
                    resolution=float(p['res']), rotation=float(p['rot']),
                    scale=float(p['scale']), ratio=float(p['ratio']),
                    mirror=int(bool(p['mirror'])))

    def saved(row):
        get_existing_transforms.clear()
        st.success(f"Saved manual transform id={transform_id}: bregma ({p['rx']:.1f}, "
                   f"{p['ry']:.1f}) px, {p['res']:.5f} mm/px, rotation {p['rot']:.2f}°, "
                   f"scale {p['scale']:.3f}, ratio {p['ratio']:.3f}"
                   f"{', mirrored' if p['mirror'] else ''}.")

    _save_button('Save manual transform', WidefieldAtlasTransform, manual_row,
                 f'{base}_save', saved)


def _atlas_landmarks_subtab(sel_key, atlas_name, transform_id, mean_proj, atlas_row,
                            contours, WidefieldAtlasTransform, get_existing_transforms):
    from . import image_canvas
    from ..utils import similarity_from_landmarks, transform_coordinates
    if not image_canvas.available():
        _canvas_unavailable()
        return
    subject_name = sel_key['subject_name']
    session_name = sel_key['session_name']
    dataset_name = sel_key['dataset_name']
    img_h, img_w = mean_proj.shape[:2]
    proj = np.squeeze(np.asarray(atlas_row['projection']))
    atlas_res = float(atlas_row['resolution'])             # mm / atlas pixel
    ref_row_a, ref_col_a = atlas_row['reference_point']    # [row, col]
    atlas_h, atlas_w = proj.shape[:2]
    scope = _manual_scope(sel_key, atlas_name, transform_id)
    base = f'at_l_{scope}'
    rows_key, rev_key = f'{base}_pairs', f'{base}_rev'

    # [[image x, image y, atlas x mm, atlas y mm], ...] (NaN = missing);
    # on first load of this transform, pre-populate from a saved landmark transform.
    if rows_key not in st.session_state:
        saved = next((r for r in get_existing_transforms(
                          subject_name, session_name, dataset_name, atlas_name)
                      if r['atlas_transform_id'] == transform_id
                      and r['transform_type'] == 'landmarks'), None)
        rows = []
        if saved and saved.get('landmarks') is not None \
                and saved.get('landmarks_match') is not None:
            lm, lmm = saved['landmarks'], saved['landmarks_match']    # atlas mm, widefield px
            rows = [[float(a), float(b), float(c), float(d)]
                    for a, b, c, d in zip(lmm['x'], lmm['y'], lm['x'], lm['y'])]
        st.session_state[rows_key] = rows
        st.session_state[rev_key] = st.session_state.get(rev_key, 0) + 1

    committed = image_canvas.landmarks_canvas(
        key=f'{base}_canvas', image_url=_canvas_image_url(mean_proj), img_w=img_w, img_h=img_h,
        atlas_url=_canvas_image_url(proj), atlas_w=atlas_w, atlas_h=atlas_h,
        atlas_ref=(ref_col_a, ref_row_a), atlas_res=atlas_res,
        contours=_contours_payload(atlas_name, contours),
        pairs=st.session_state[rows_key], rev=st.session_state[rev_key])
    if committed is not None:
        st.session_state[rows_key] = [[np.nan if v is None else float(v) for v in r]
                                      for r in committed]
    arr = np.asarray(st.session_state[rows_key], dtype=float).reshape(-1, 4)
    complete = np.isfinite(arr).all(axis=1)
    n_pairs = int(complete.sum())

    if n_pairs < 2:
        st.info('Add at least 2 complete pairs to save (3+ give an error estimate).')
        return
    names = [f'lm{i}' for i in range(n_pairs)]

    def landmarks_row():
        return dict(**sel_key, atlas_name=atlas_name, atlas_transform_id=transform_id,
                    transform_type='landmarks',
                    landmarks=dict(x=arr[complete, 2].tolist(), y=arr[complete, 3].tolist(),
                                   name=names, color=['k'] * n_pairs),
                    landmarks_match=dict(x=arr[complete, 0].tolist(),
                                         y=arr[complete, 1].tolist(),
                                         name=names, color=['k'] * n_pairs))

    def saved(row):
        get_existing_transforms.clear()
        M = similarity_from_landmarks(arr[complete, 2:], arr[complete, :2])
        err = np.linalg.norm(transform_coordinates(arr[complete, 2:], M) - arr[complete, :2], axis=1)
        st.success(f'Saved landmark transform id={transform_id} with {n_pairs} pairs '
                   f'(RMS {np.sqrt(np.mean(err ** 2)):.1f} px).')

    _save_button(f'Save landmark transform ({n_pairs} pairs)', WidefieldAtlasTransform,
                 landmarks_row, f'{base}_save', saved)


def _render_registration_check(target, warped_source, mask=None):
    """Red/cyan overlay of the target (red) and the registered source (cyan):
    well-registered vessels look grey, misregistered ones show colour fringes."""
    from .common import _normalize_with_pct
    t = _normalize_with_pct(np.nan_to_num(target)).astype(float)
    w = _normalize_with_pct(np.nan_to_num(warped_source)).astype(float)
    if mask is not None:
        t = t * mask; w = w * mask
    rgb = np.stack([t, w, w], axis=-1).clip(0, 255).astype(np.uint8)
    return _to_base64(rgb)


def _atlas_infer_subtab(sel_key, atlas_name, transform_id, ref_image, contours,
                        imaging_window, stack_ids, analysis_id,
                        WidefieldAtlasTransform, get_existing_transforms,
                        get_subject_transforms, get_mean_proj_at):
    """Infer this session's transform by registering it to another session of
    the same animal that already has one (`WidefieldAtlasTransform.infer_from_existing`)."""
    from ..utils import warp_image, auto_brain_mask, build_atlas_transform

    subject_name = sel_key['subject_name']
    session_name = sel_key['session_name']
    dataset_name = sel_key['dataset_name']
    scope = _manual_scope(sel_key, atlas_name, transform_id)
    result_key = f'at_i_{scope}_result'

    candidates = [r for r in get_subject_transforms(subject_name, atlas_name)
                  if not (r['session_name'] == session_name and r['dataset_name'] == dataset_name)]
    if not candidates:
        st.info(f'No other WidefieldAtlasTransform for {subject_name} / {atlas_name} to infer from. '
                'Register one session with the Manual or Landmarks tool first.')
        return
    if not stack_ids:
        st.info('The registration uses the WfieldStack mean projection; run a WfieldStack '
                'analysis for this session first.')
        return

    def _label(r):
        return (f"{r['session_name']} / {r['dataset_name']}  (id {r['atlas_transform_id']}, "
                f"{r['transform_type']}, {r['resolution'] or float('nan'):.4f} mm/px, "
                f"{r['rotation'] or 0.:.1f}°)")
    # default to the most recent session before this one (same rig configuration is likely)
    before = [i for i, r in enumerate(candidates) if r['session_name'] < session_name]
    default_idx = before[-1] if before else len(candidates) - 1
    sel = st.selectbox('Infer from', range(len(candidates)), index=default_idx,
                       format_func=lambda i: _label(candidates[i]), key=f'at_i_{scope}_src')
    src = candidates[sel]
    src_key = dict(subject_name=subject_name, session_name=src['session_name'],
                   dataset_name=src['dataset_name'], atlas_name=atlas_name,
                   atlas_transform_id=src['atlas_transform_id'])

    with st.expander('Registration options'):
        oc1, oc2, oc3 = st.columns(3)
        s_lo, s_hi = oc1.slider('Scale range (source px → this px)', 0.2, 5.0, (0.4, 3.0),
                                step=0.1, key=f'at_i_{scope}_scales',
                                help='0.5 = this session is binned 2x relative to the source; '
                                     '>1 = this session is zoomed in.')
        max_ang = oc2.slider('Rotation search (±°)', 5, 90, 25, step=5, key=f'at_i_{scope}_ang')
        n_starts = oc3.number_input('Starts refined', 1, 10, 3, key=f'at_i_{scope}_starts')
        windows_only = st.checkbox('No image registration: carry the transform through the two imaging windows only',
                                   value=False, key=f'at_i_{scope}_windows',
                                   help='When the images cannot be matched (e.g. the surface changed after an injection): '
                                        'scale from the two window radii, shift from the two centres, no rotation. Both '
                                        'sessions need a drawn ImagingWindow. Adjust the rotation in the Manual tab afterwards.')
        force_auto = st.checkbox('Ignore ImagingWindow masks (use automatic brain masks)',
                                 value=False, key=f'at_i_{scope}_auto',
                                 help='By default the ImagingWindow circle of each session '
                                      '(or of another dataset of the same session) masks the '
                                      'image; without one an Otsu mask of the window is used.')
        st.caption('The source image is high-pass filtered and registered to this session\'s '
                   'mean projection with a similarity transform (scale, rotation, shift); '
                   'the atlas transform is composed with it. Check the overlay before saving.')

    if st.button('Infer from existing', type='primary', key=f'at_i_{scope}_run'):
        with st.spinner('Registering images… (about a minute)'):
            try:
                target_image = get_mean_proj_at(subject_name, session_name, dataset_name,
                                                int(analysis_id))
                kw = dict(target_image=target_image, method='windows' if windows_only else 'registration')
                if not windows_only:
                    kw.update(scales=np.geomspace(s_lo, s_hi, max(5, int(np.log(s_hi / s_lo) / np.log(1.05)) + 1)),
                              angles=np.arange(-max_ang, max_ang + 0.1, 2.5),
                              n_starts=int(n_starts))
                if force_auto and not windows_only:
                    src_img = WidefieldAtlasTransform._registration_image(src_key)[0]
                    kw.update(source_image=src_img, source_mask=auto_brain_mask(src_img),
                              target_mask=auto_brain_mask(target_image))
                row, info = WidefieldAtlasTransform().infer_from_existing(
                    sel_key, source=src_key, atlas_transform_id=transform_id, **kw)
                st.session_state[result_key] = (row, info)
            except Exception as exc:
                st.session_state.pop(result_key, None)
                st.error(f'Registration failed: {exc}')

    if result_key not in st.session_state:
        return
    row, info = st.session_state[result_key]
    if info['source_key'] != src_key:
        st.caption('Result below is for a different source; press *Infer from existing* to redo.')

    m1, m2, m3, m4 = st.columns(4)
    m1.metric('NCC (match quality)', f"{info['ncc']:.3f}",
              help='Masked normalised cross-correlation of the high-passed images. '
                   'Above ~0.5 is a confident match for same-magnification sessions; '
                   'below ~0.3 inspect the overlay carefully.')
    if info['ncc'] < 0.3:
        st.warning('Low match score: the two images may not share enough vessel pattern (e.g. after an injection). '
                   'Check the overlay; if it is wrong, use "carry through the imaging windows" and set the rotation in '
                   'the Manual tab, or the Landmarks tool.')
    if info.get('method') == 'windows':
        st.info('Transform carried through the two imaging windows only (no image registration, rotation 0): '
                'set the rotation by eye in the Manual tab.')
    m2.metric('Scale (source → this)', f"{info['scale']:.3f}")
    m3.metric('Rotation (°)', f"{info['rotation']:.2f}")
    m4.metric('Shift (px)', f"{info['translation'][0]:.1f}, {info['translation'][1]:.1f}")
    rp = row['reference_point']
    st.write(f"Inferred: bregma ({rp[0]:.1f}, {rp[1]:.1f}) px · resolution {row['resolution']:.5f} mm/px · "
             f"rotation {row['rotation']:.2f}° · scale {row['scale']:.3f} · ratio {row['ratio']:.3f} · "
             f"mirror {row['mirror']}  —  masks: source {info['source_mask_from']}, "
             f"this {info['target_mask_from']}")

    target = info['target_image']
    img_h, img_w = target.shape[:2]
    warped = warp_image(info['source_image'], info['matrix'], target.shape)
    warped_mask = warp_image(info['source_mask'].astype(float), info['matrix'], target.shape) > 0.5
    pc1, pc2, pc3 = st.columns(3)
    with pc1:
        st.caption(f"Source: {src['session_name']}")
        Ms = (WidefieldAtlasTransform & src_key).get_transform()
        url = _render_atlas_overlay(info['source_image'], contours, Ms)
        sh, sw = info['source_image'].shape[:2]
        st.altair_chart(_altair_image(url, sw, sh, title='Source + its atlas', width=300),
                        width='content')
    with pc2:
        st.caption('This session + inferred atlas')
        M_inf = build_atlas_transform(rp, row['resolution'], row['rotation'], row['scale'],
                                      row['ratio'], bool(row['mirror']))
        url = _render_atlas_overlay(ref_image, contours, M_inf)
        st.altair_chart(_altair_image(url, img_w, img_h, title='Inferred transform', width=300),
                        width='content')
    with pc3:
        st.caption('Registration check: this session (red) vs registered source (cyan)')
        url = _render_registration_check(target, warped, warped_mask & info['target_mask'])
        st.altair_chart(_altair_image(url, img_w, img_h, title='Grey = aligned vessels', width=300),
                        width='content')

    bc1, bc2 = st.columns(2)
    def saved(_):
        get_existing_transforms.clear()
        get_subject_transforms.clear()
        st.toast(f'Saved inferred transform id={transform_id} for {session_name} / {dataset_name}.')
        st.rerun(scope='fragment')

    _save_button(f'Save as transform id {transform_id}', WidefieldAtlasTransform,
                 lambda: dict(row, atlas_transform_id=int(transform_id)), f'at_i_{scope}_save',
                 saved, where=bc1)
    if bc2.button('Edit in Manual', key=f'at_i_{scope}_edit',
                  help='Load the inferred parameters into the Manual sliders to adjust them'):
        _set_manual_params(scope, rx=float(rp[0]), ry=float(rp[1]), rot=float(row['rotation']),
                           scale=float(row['scale']), ratio=float(row['ratio']),
                           res=float(row['resolution']), mirror=bool(row['mirror']))
        st.session_state['at_active_view_next'] = 'Manual'
        st.rerun(scope='fragment')
