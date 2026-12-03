import numpy as np
import streamlit as st

from . import image_canvas
from .common import _tab_cache_factory, _refresh_button, _save_button


@st.fragment
def _window_mask_tab(schema, WfieldParameters, WfieldStack):
    from ..pluginschema import ImagingWindow
    from skimage.measure import CircleModel

    sel_key = st.session_state.get('wf_selected_key')
    if not sel_key:
        st.info('Select a session in the Sessions & Parameters tab first.')
        return

    subject_name = sel_key['subject_name']
    session_name = sel_key['session_name']
    dataset_name = sel_key['dataset_name']
    widefield_key = dict(subject_name=subject_name,
                         session_name=session_name,
                         dataset_name=dataset_name)
    cache = _tab_cache_factory('refresh_window')
    _refresh_button('refresh_window')

    @cache
    def get_imaging_window(subject_name, session_name, dataset_name):
        rows = (ImagingWindow & widefield_key).fetch(as_dict=True)
        return rows[0] if rows else None

    existing = get_imaging_window(subject_name, session_name, dataset_name)
    if existing:
        cp = existing.get('circle_parameters')
        res = existing.get('resolution')
        info_parts = []
        if cp is not None:
            cp = np.asarray(cp)
            info_parts.append(f'center=({cp[0]:.0f}, {cp[1]:.0f})  radius={cp[2]:.1f} px')
        if res is not None:
            info_parts.append(f'resolution={res:.4f} mm/px')
        st.success('ImagingWindow entry exists — ' + ('  |  '.join(info_parts) if info_parts else ''))


    @cache
    def get_stack_ids(subject_name, session_name, dataset_name):
        return list((WfieldStack & widefield_key).fetch('wfield_analysis_id', as_dict=False))

    analysis_ids = get_stack_ids(subject_name, session_name, dataset_name)

    col_sel, col_win = st.columns([2, 1])
    saved_size = existing.get('window_size') if existing else None
    windowsize = col_win.number_input('Window size (mm)', step=0.5, min_value=0.1,
                                      value=float(saved_size) if saved_size else 5.0,
                                      help='Diameter of the imaging window; sets the resolution '
                                           '(mm/px) from the fitted radius.')

    if analysis_ids:
        analysis_id = col_sel.selectbox('Reference image (wfield_analysis_id)', analysis_ids,
                                        key='wf_mask_aid')
    else:
        col_sel.info('No WfieldStack results — cannot display a reference image.')
        return

    @cache
    def get_image(subject_name, session_name, dataset_name, analysis_id):
        key = dict(subject_name=subject_name, session_name=session_name,
                   dataset_name=dataset_name, wfield_analysis_id=analysis_id)
        arr = np.squeeze((WfieldStack & key).fetch1('mean_proj'))
        return (arr[0] if arr.ndim == 3 else arr).astype(np.float32)

    with st.spinner('Loading image…'):
        arr = get_image(subject_name, session_name, dataset_name, int(analysis_id))
    h, w = arr.shape

    if not image_canvas.available():
        st.warning('Placing the window points needs Streamlit ≥ 1.51 (`st.components.v2`).')
        return

    # The points live in the browser while you edit (click, drag, right-click);
    # it sends them here when an edit ends. Bumping the revision pushes new ones to it.
    scope    = f'{subject_name}|{session_name}|{dataset_name}'
    pts_key  = f'wf_mask_pts_{scope}'
    rev_key  = f'wf_mask_rev_{scope}'
    if pts_key not in st.session_state:
        # start from the saved points so the circle shows at once
        st.session_state[pts_key] = (np.asarray(existing['points'], dtype=float).tolist()
                                     if existing and existing.get('points') is not None else [])
        st.session_state[rev_key] = st.session_state.get(rev_key, 0) + 1

    committed = image_canvas.circle_canvas(
        key=f'wf_mask_canvas_{scope}', image_url=image_canvas.image_url(arr), img_w=w, img_h=h,
        points=st.session_state[pts_key], rev=st.session_state[rev_key], window_mm=windowsize)
    if committed is not None:
        st.session_state[pts_key] = [[float(x), float(y)] for x, y in committed]
    points = st.session_state[pts_key]

    circlepar = None
    if len(points) >= 3:
        cmod = CircleModel()
        if cmod.estimate(np.array(points, dtype=float)):
            circlepar = cmod.params  # (xc, yc, r)

    if circlepar is not None:
        xc, yc, r = circlepar
        resolution = windowsize / (2 * r) if r > 0 else None
        def window_row():
            return dict(**widefield_key, window_size=float(windowsize),
                        resolution=float(resolution) if resolution else None,
                        points=np.array(points, dtype=float),
                        circle_parameters=np.array([xc, yc, r], dtype=float))

        def saved(_):
            get_imaging_window.clear()
            st.toast(f'Saved ImagingWindow — center=({xc:.0f}, {yc:.0f}), '
                     f'radius={r:.1f} px, resolution={resolution:.4f} mm/px.')
            st.rerun()

        _save_button('Save to ImagingWindow', ImagingWindow, window_row, 'wf_mask_save', saved)

    if existing:
        with st.expander('Delete ImagingWindow entry'):
            st.warning('Permanently removes this ImagingWindow from the database.')
            if st.button('Confirm delete', type='primary', key='wf_mask_delete'):
                (ImagingWindow & widefield_key).delete(safemode=False)
                get_imaging_window.clear()
                st.session_state.pop(pts_key, None)       # starts again from no points
                st.rerun()
