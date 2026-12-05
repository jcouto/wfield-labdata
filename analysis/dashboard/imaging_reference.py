import numpy as np
import pandas as pd
import streamlit as st

from . import image_canvas
from .common import (_normalize_image, _to_base64, _altair_image, _plural, _UNALIGNED_COLOR,
                     _tab_cache_factory, _refresh_button, _save_button)


def _alignment_status(tp_sessions, alignments, ref_num):
    """One row per TwoPhoton dataset with its alignment to reference ``ref_num``
    (``aligned`` False and empty parameters when it has none)."""
    df = pd.DataFrame(tp_sessions)[['session_name', 'dataset_name', 'n_planes', 'n_channels',
                                    'magnification']]
    if alignments.empty:
        df['aligned'] = False
    else:
        a = alignments[alignments['ref_num'] == ref_num].drop(columns='ref_num')
        df = df.merge(a, on=['session_name', 'dataset_name'], how='left', indicator='_m')
        df['aligned'] = df.pop('_m') == 'both'
    df.insert(2, 'aligned', df.pop('aligned'))
    return df.sort_values(['session_name', 'dataset_name']).reset_index(drop=True)


_STATUS_FORMAT = {'magnification': '{:g}', 'rotation': '{:.2f}', 'scale': '{:.4f}',
                  'ratio': '{:.3f}', 'origin_x': '{:.1f}', 'origin_y': '{:.1f}',
                  'fov_row': '{:.0f}', 'fov_col': '{:.0f}'}


def _style_status(df):
    """Shade the datasets without an alignment (``aligned`` False)."""
    fmt = {k: v for k, v in _STATUS_FORMAT.items() if k in df.columns}
    return (df.style
            .apply(lambda r: ['' if r['aligned'] else f'background-color: {_UNALIGNED_COLOR}']
                   * len(r), axis=1)
            .format(fmt, na_rep=''))


@st.fragment
def _imaging_reference_tab(schema, WfieldParameters, WfieldStack):
    from ..pluginschema import ImagingWindow, ImagingReference, TwoPhotonReferenceAlignment

    sel_key = st.session_state.get('wf_selected_key')
    if not sel_key:
        st.info('Select a session in the Sessions & Parameters tab first.')
        return

    subject_name = sel_key['subject_name']


    st.subheader('Widefield Reference')
    cache = _tab_cache_factory('refresh_imaging_ref')
    _refresh_button('refresh_imaging_ref')

    @cache
    def get_imaging_refs(subject_name):
        rows = (ImagingReference & dict(subject_name=subject_name)).fetch(
            'ref_num', 'ref_session', 'ref_dataset', as_dict=True)
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values('ref_num').reset_index(drop=True)

    @cache
    def get_stored_ref_image(subject_name, ref_num):
        rows = (ImagingReference & dict(subject_name=subject_name,
                                         ref_num=ref_num)).fetch(as_dict=True)
        if not rows:
            return None
        return np.squeeze(np.asarray(rows[0]['ref_image'])).astype(np.float32)

    @cache
    def get_wf_stacks(subject_name):
        return list((WfieldStack & dict(subject_name=subject_name)).fetch(
            'session_name', 'dataset_name', 'wfield_analysis_id', as_dict=True))

    @cache
    def get_wf_mean_for_ref(subject_name, session_name, dataset_name, analysis_id):
        key = dict(subject_name=subject_name, session_name=session_name,
                   dataset_name=dataset_name, wfield_analysis_id=analysis_id)
        mp = (WfieldStack & key).fetch1('mean_proj')
        arr = np.squeeze(mp)
        if arr.ndim == 3:
            arr = arr[0]
        return arr.astype(np.float32)

    @cache
    def get_window_for_session(subject_name, session_name, dataset_name):
        rows = (ImagingWindow & dict(subject_name=subject_name,
                                     session_name=session_name,
                                     dataset_name=dataset_name)).fetch(as_dict=True)
        return rows[0] if rows else None

    @cache
    def get_session_ref_files(subject_name, session_name):
        rows = (schema.Dataset.DataFiles
                & dict(subject_name=subject_name, session_name=session_name)
                ).fetch('dataset_name', 'file_path', as_dict=True)
        return [(r['dataset_name'], r['file_path'])
                for r in rows
                if r['file_path'].lower().endswith(('.tif', '.tiff', '.mat'))]

    @cache
    def load_ref_file(file_path):
        local = (schema.File & dict(file_path=file_path)).get()[0]
        if str(local).lower().endswith('.mat'):
            from scipy.io import loadmat
            arr = loadmat(local)['img'].astype(np.float32)
        else:
            import tifffile
            arr = tifffile.imread(local).astype(np.float32)
        arr = np.squeeze(arr)
        while arr.ndim > 2:
            arr = np.take(arr, 0, axis=int(np.argmin(arr.shape)))
        return arr

    existing_refs = get_imaging_refs(subject_name)
    if not existing_refs.empty:
        st.dataframe(existing_refs, hide_index=True)
    else:
        st.info('No ImagingReference entries yet for this subject.')

    wf_stacks = get_wf_stacks(subject_name)
    if not wf_stacks:
        st.info('No WfieldStack results available for this subject — run analysis first.')
    else:
        next_num = 0 if existing_refs.empty else int(existing_refs['ref_num'].max()) + 1
        with st.expander('Add ImagingReference', expanded=existing_refs.empty):
            col1, col2 = st.columns([3, 1])
            ref_num = col2.number_input('ref_num', value=next_num, step=1, min_value=0,
                                         key='ir_ref_num')
            stack_labels = [
                f"{r['session_name']} / {r['dataset_name']} (id={r['wfield_analysis_id']})"
                for r in wf_stacks]
            sel_stack = col1.selectbox('Widefield session (with WfieldStack)', stack_labels,
                                        key='ir_stack_sel')
            sr = wf_stacks[stack_labels.index(sel_stack)]
            rsess = sr['session_name']
            rdset = sr['dataset_name']
            raid  = int(sr['wfield_analysis_id'])

            with st.spinner('Loading image…'):
                raw_ref = get_wf_mean_for_ref(subject_name, rsess, rdset, raid)
            win = get_window_for_session(subject_name, rsess, rdset)

            wf_ref_files = get_session_ref_files(subject_name, rsess)
            if wf_ref_files:
                from pathlib import Path
                _DEFAULT = 'WfieldStack mean_proj (default)'
                ref_src = {_DEFAULT: None,
                           **{f"{ds}:  {Path(fp).name}": fp for ds, fp in wf_ref_files}}
                sel_src = st.selectbox('ref_image source', list(ref_src.keys()),
                                        key='ir_ref_src')
                if ref_src[sel_src] is not None:
                    with st.spinner('Loading file…'):
                        raw_ref = load_ref_file(ref_src[sel_src])

            rh0, rw0 = raw_ref.shape
            disp_arr = np.stack([_normalize_image(raw_ref)] * 3, axis=-1)
            if win and win.get('circle_parameters') is not None:
                from PIL import Image as PILImage, ImageDraw
                cp = np.asarray(win['circle_parameters'])
                xc0, yc0, rad0 = cp
                pil_img = PILImage.fromarray(disp_arr)
                draw = ImageDraw.Draw(pil_img)
                draw.ellipse([xc0 - rad0, yc0 - rad0, xc0 + rad0, yc0 + rad0],
                             outline=(255, 60, 60), width=3)
                disp_arr = np.array(pil_img)
                res0 = win.get('resolution')
                st.caption(f'ImagingWindow: center=({xc0:.0f}, {yc0:.0f}), '
                           f'radius={rad0:.1f} px'
                           + (f', resolution={res0:.4f} mm/px' if res0 else ''))

            cw0 = 350
            st.altair_chart(
                _altair_image(_to_base64(disp_arr), rw0, rh0,
                              title='Reference image (stored as uint16)', width=cw0),
                width='content')

            def saved_ref(_):
                get_imaging_refs.clear()
                get_stored_ref_image.clear()
                st.toast(f'Saved ImagingReference ref_num={ref_num} ({rsess} / {rdset})')
                st.rerun()

            _save_button('Save as ImagingReference', ImagingReference,
                         lambda: dict(subject_name=subject_name, ref_num=int(ref_num),
                                      ref_session=rsess, ref_dataset=rdset,
                                      ref_image=raw_ref.astype(np.uint16)),
                         'ir_save', saved_ref)


    st.divider()
    st.subheader('TwoPhoton Alignment')

    if existing_refs.empty:
        st.info('Create an ImagingReference above first.')
        return

    @cache
    def get_2p_alignments(subject_name):
        rows = (TwoPhotonReferenceAlignment & dict(subject_name=subject_name)).fetch(
            'ref_num', 'session_name', 'dataset_name',
            'rotation', 'scale', 'transpose', 'ratio', 'origin', 'fov_offset', as_dict=True)
        if not rows:
            return pd.DataFrame()
        for r in rows:
            o = np.asarray(r.pop('origin')).ravel() if r.get('origin') is not None else None
            r['origin_x'] = float(o[0]) if o is not None else None
            r['origin_y'] = float(o[1]) if o is not None else None
            fov = r.pop('fov_offset')
            fov = np.asarray(fov).ravel() if fov is not None else (0, 0)
            r['fov_row'], r['fov_col'] = int(fov[0]), int(fov[1])
        return pd.DataFrame(rows)

    @cache
    def get_tp_sessions(subject_name):
        try:
            from labdata.schema import TwoPhoton
            return list((TwoPhoton & dict(subject_name=subject_name)).fetch(
                'session_name', 'dataset_name', 'n_planes', 'n_channels', 'magnification',
                as_dict=True))
        except Exception:
            return []

    alignments = get_2p_alignments(subject_name)
    tp_sessions = get_tp_sessions(subject_name)
    if not tp_sessions:
        if not alignments.empty:
            st.dataframe(alignments, hide_index=True)
        st.info('No TwoPhoton datasets found for this subject.')
        return

    col_ref, col_tp = st.columns(2)

    ref_opts = {
        f"ref {int(r['ref_num'])}: {r['ref_session']}/{r['ref_dataset']}": int(r['ref_num'])
        for _, r in existing_refs.iterrows()
    }
    sel_ref_lbl = col_ref.selectbox('ImagingReference', list(ref_opts.keys()),
                                     key='ir_ref_sel')
    sel_ref_num = ref_opts[sel_ref_lbl]

    status = _alignment_status(tp_sessions, alignments, sel_ref_num)
    is_aligned = dict(zip(zip(status['session_name'], status['dataset_name']), status['aligned']))
    tp_keys = [(r['session_name'], r['dataset_name']) for r in tp_sessions]
    tp_labels = [f'{s} / {d}' + ('' if is_aligned[(s, d)] else '  🔴 not aligned')
                 for s, d in tp_keys]
    # The label of a dataset changes when it gets (or, on another reference, lacks) an
    # alignment: keep the selected dataset rather than falling back to the first one.
    prev_key = st.session_state.get('ir_tp_key')
    if st.session_state.get('ir_tp_sel') not in (None, *tp_labels) and prev_key in tp_keys:
        st.session_state['ir_tp_sel'] = tp_labels[tp_keys.index(prev_key)]
    sel_tp_lbl = col_tp.selectbox('TwoPhoton dataset', tp_labels, key='ir_tp_sel')
    tp_row = tp_sessions[tp_labels.index(sel_tp_lbl)]
    st.session_state['ir_tp_key'] = (tp_row['session_name'], tp_row['dataset_name'])

    n_aligned = int(status['aligned'].sum())
    st.caption(f'{n_aligned} of {_plural(len(status), "TwoPhoton dataset")} aligned to ref '
               f'{sel_ref_num}' + ('.' if n_aligned == len(status)
                                   else '; red rows have no alignment to it yet.'))
    st.dataframe(_style_status(status), hide_index=True)

    @cache
    def get_dataset_files(subject_name, session_name):
        rows = (schema.Dataset.DataFiles
                & dict(subject_name=subject_name, session_name=session_name)
                ).fetch('dataset_name', 'file_path', as_dict=True)
        return [(r['dataset_name'], r['file_path']) for r in rows]

    @cache
    def load_datafile_raw(file_path):
        """Load without collapsing channels — returns squeezed array of any ndim."""
        local = (schema.File & dict(file_path=file_path)).get()[0]
        lname = str(local).lower()
        if lname.endswith(('.tif', '.tiff')):
            import tifffile
            arr = tifffile.imread(local)
        elif lname.endswith('.npy'):
            arr = np.load(local)
        elif lname.endswith('.mat'):
            from scipy.io import loadmat
            arr = loadmat(local)['img']
        else:
            from PIL import Image as PILImage
            arr = np.array(PILImage.open(local).convert('L'))
        return np.squeeze(arr).astype(np.float32)

    @cache
    def get_saved_alignment(subject_name, ref_num, session_name, dataset_name):
        rows = (TwoPhotonReferenceAlignment & dict(
            subject_name=subject_name, ref_num=ref_num,
            session_name=session_name, dataset_name=dataset_name,
        )).fetch(as_dict=True)
        return rows[0] if rows else None

    @cache
    def get_cell_seg_entries(subject_name, session_name, dataset_name):
        try:
            from labdata.schema import CellSegmentation, CellSegmentationParams
            rows = list((CellSegmentation & dict(subject_name=subject_name,
                                                 session_name=session_name,
                                                 dataset_name=dataset_name)).fetch(
                'parameter_set_num', 'n_rois', as_dict=True))
            if not rows:
                return []
            param_keys = [dict(parameter_set_num=r['parameter_set_num']) for r in rows]
            params = {p['parameter_set_num']: p for p in
                      (CellSegmentationParams & param_keys).fetch(as_dict=True)}
            for r in rows:
                p = params.get(r['parameter_set_num'], {})
                r['label'] = (f"params={r['parameter_set_num']} "
                              f"({p.get('algorithm_name', '?')}, {r['n_rois']} ROIs)")
            return rows
        except Exception:
            return []

    @cache
    def get_seg_dims(subject_name, session_name, dataset_name):
        try:
            from labdata.schema import CellSegmentation
            dims = (CellSegmentation.Plane & dict(subject_name=subject_name, session_name=session_name,
                                                  dataset_name=dataset_name)).fetch('dims')
            return sorted({(int(d[0]), int(d[1])) for d in dims if d is not None})
        except Exception:
            return []

    @cache
    def get_cell_seg_proj_list(subject_name, session_name, dataset_name, parameter_set_num):
        try:
            from labdata.schema import CellSegmentation
            key = dict(subject_name=subject_name, session_name=session_name,
                       dataset_name=dataset_name, parameter_set_num=parameter_set_num)
            return list((CellSegmentation.Projection & key).fetch(
                'plane_num', 'proj_name', as_dict=True))
        except Exception:
            return []

    @cache
    def load_cell_seg_proj(subject_name, session_name, dataset_name,
                           parameter_set_num, plane_num, proj_name):
        from labdata.schema import CellSegmentation
        key = dict(subject_name=subject_name, session_name=session_name,
                   dataset_name=dataset_name, parameter_set_num=parameter_set_num,
                   plane_num=plane_num, proj_name=proj_name)
        return np.squeeze(np.asarray(
            (CellSegmentation.Projection & key).fetch1('proj_im')
        )).astype(np.float32)

    src_type = st.radio('Image source', ['File from DataFiles', 'CellSegmentation projection',
                                         'Upload an image'],
                        horizontal=True, key='ir_src_type')

    if src_type == 'File from DataFiles':
        ds_files = get_dataset_files(subject_name, tp_row['session_name'])
        if not ds_files:
            st.info('No files in Dataset.DataFiles for this session.')
            return

        from pathlib import Path
        file_map = {f"{ds}:  {Path(fp).name}": fp for ds, fp in ds_files}
        _NO_SEL = '— select a file —'
        sel_file = st.selectbox('File from DataFiles', [_NO_SEL] + list(file_map.keys()),
                                 key='ir_ds_file')
        if sel_file == _NO_SEL:
            st.caption('Select a file to use as the 2P reference image.')
            return

        fkey = f'ir_fit_{sel_file}'
        if st.button('↺ Reload file', key='ir_reload_file') and fkey in st.session_state:
            del st.session_state[fkey]
        if fkey not in st.session_state:
            try:
                with st.spinner('Loading…'):
                    st.session_state[fkey] = load_datafile_raw(file_map[sel_file])
            except Exception as exc:
                st.error(f'Failed to load {sel_file}: {exc}')
                return

        raw_img = st.session_state[fkey]

        if raw_img.ndim > 2:
            ch_ax = int(np.argmin(raw_img.shape))
            n_ch  = raw_img.shape[ch_ax]
            sel_ch = st.selectbox(f'Channel (axis {ch_ax}, {n_ch} available)',
                                  list(range(n_ch)), key='ir_ch_sel')
            fit_img = np.take(raw_img, sel_ch, axis=ch_ax)
        else:
            fit_img = raw_img

        st.caption(f'2P image: {raw_img.shape}  →  using {fit_img.shape[0]} rows × {fit_img.shape[1]} cols')

    elif src_type == 'Upload an image':   # any image of this field, e.g. a snapshot of the surface vessels
        up = st.file_uploader('Image file (tif, png, jpg or npy)',
                              type=['tif', 'tiff', 'png', 'jpg', 'jpeg', 'npy'], key='ir_upload')
        if up is None:
            st.caption('Upload an image of this field, e.g. a snapshot of the surface vessels.')
            return
        ukey = f'ir_up_{up.name}_{up.size}'
        if ukey not in st.session_state:
            import io
            data = io.BytesIO(up.getvalue())
            name = up.name.lower()
            try:
                if name.endswith(('.tif', '.tiff')):
                    import tifffile
                    arr = tifffile.imread(data)
                elif name.endswith('.npy'):
                    arr = np.load(data)
                else:
                    from PIL import Image as PILImage
                    arr = np.array(PILImage.open(data).convert('L'))
            except Exception as exc:
                st.error(f'Could not read {up.name}: {exc}')
                return
            st.session_state[ukey] = np.squeeze(arr).astype(np.float32)
        raw_img = st.session_state[ukey]
        if raw_img.ndim > 2:
            ax = int(np.argmin(raw_img.shape))
            opts = ['average'] + list(range(raw_img.shape[ax]))
            pick = st.selectbox(f'Frame / channel (axis {ax}, {raw_img.shape[ax]} available)', opts,
                                key='ir_up_frame')
            fit_img = raw_img.mean(ax) if pick == 'average' else np.take(raw_img, pick, axis=ax)
        else:
            fit_img = raw_img
        st.caption(f'Uploaded image {up.name}: {raw_img.shape}  →  using {fit_img.shape[0]} rows × '
                   f'{fit_img.shape[1]} cols')

    else:  # CellSegmentation projection
        cs_entries = get_cell_seg_entries(subject_name, tp_row['session_name'],
                                          tp_row['dataset_name'])
        if not cs_entries:
            st.info('No CellSegmentation entries found for this dataset.')
            return

        cs_labels = [r['label'] for r in cs_entries]
        sel_cs_lbl = st.selectbox('CellSegmentation entry', cs_labels, key='ir_cs_entry')
        cs_row = cs_entries[cs_labels.index(sel_cs_lbl)]

        proj_rows = get_cell_seg_proj_list(subject_name, tp_row['session_name'],
                                           tp_row['dataset_name'],
                                           cs_row['parameter_set_num'])
        if not proj_rows:
            st.info('No projections found for this segmentation entry.')
            return

        planes     = sorted(set(r['plane_num'] for r in proj_rows))
        proj_names = sorted(set(r['proj_name'] for r in proj_rows))

        pc1, pc2 = st.columns(2)
        sel_plane = pc1.selectbox('Plane', planes, key='ir_cs_plane')
        sel_proj  = pc2.selectbox('Projection', proj_names, key='ir_cs_proj')

        cs_img_key = f'ir_cs_{cs_row["parameter_set_num"]}_{sel_plane}_{sel_proj}'
        if st.button('↺ Reload projection', key='ir_cs_reload') and cs_img_key in st.session_state:
            del st.session_state[cs_img_key]
        if cs_img_key not in st.session_state:
            try:
                with st.spinner('Loading projection…'):
                    st.session_state[cs_img_key] = load_cell_seg_proj(
                        subject_name, tp_row['session_name'], tp_row['dataset_name'],
                        cs_row['parameter_set_num'], sel_plane, sel_proj)
            except Exception as exc:
                st.error(f'Failed to load projection: {exc}')
                return

        fit_img = st.session_state[cs_img_key]
        mag = tp_row.get('magnification')
        mag = 'n/a' if mag is None or not np.isfinite(mag) else f'{mag:g}'
        st.markdown(f'<span style="color:black; font-size:0.875rem">CellSegmentation projection: '
                    f'plane={sel_plane}, proj={sel_proj}, '
                    f'shape={fit_img.shape[0]} rows × {fit_img.shape[1]} cols, '
                    f'magnification={mag}</span>', unsafe_allow_html=True)

    ref_img_full = get_stored_ref_image(subject_name, sel_ref_num)
    if ref_img_full is None:
        st.error('Could not load ImagingReference image.')
        return
    full_rh, full_rw = ref_img_full.shape

    ref_img = ref_img_full
    rh, rw  = ref_img.shape

    # Load existing alignment when the scope changes
    # For CellSegmentation source, include the selected CS entry, plane and projection
    # so changing any of them reloads the saved alignment parameters into the GUI
    # (alignment is per session/dataset; this just re-reads the DB on each selection).
    if src_type == 'CellSegmentation projection':
        align_scope = (f'{sel_ref_num}|cs|{tp_row["session_name"]}|{tp_row["dataset_name"]}'
                       f'|{st.session_state.get("ir_cs_entry", "")}'
                       f'|{st.session_state.get("ir_cs_plane", "")}'
                       f'|{st.session_state.get("ir_cs_proj", "")}')
    else:
        align_scope = f'{sel_ref_num}|{tp_row["session_name"]}|{tp_row["dataset_name"]}'
    def _set_align_state(saved, *, rw, rh):
        """Push an alignment row (or defaults if None) to the canvas and the FOV offset."""
        prev = st.session_state.get('ir_p') or {}
        if saved:
            origin = np.asarray(saved['origin'], dtype=float).ravel()
            fov = (np.asarray(saved['fov_offset']).ravel()
                   if saved.get('fov_offset') is not None else (0, 0))
            p = dict(ox=float(origin[0]), oy=float(origin[1]), rot=float(saved['rotation']),
                     scale=float(saved['scale']), ratio=float(saved['ratio']),
                     transpose=bool(saved['transpose']))
        else:
            fov = (0, 0)
            p = dict(ox=rw / 2., oy=rh / 2., rot=0., scale=0.1, ratio=1., transpose=False)
        p.update(alpha=prev.get('alpha', 0.5), color=prev.get('color', False))   # display only
        st.session_state['ir_p'] = p
        st.session_state['ir_rev'] = st.session_state.get('ir_rev', 0) + 1     # canvas takes it
        st.session_state['ir_fov_row'] = int(fov[0])
        st.session_state['ir_fov_col'] = int(fov[1])

    if st.session_state.get('ir_align_scope') != align_scope:
        st.session_state['ir_align_scope'] = align_scope
        saved = get_saved_alignment(subject_name, sel_ref_num,
                                    tp_row['session_name'], tp_row['dataset_name'])
        _set_align_state(saved, rw=rw, rh=rh)
        st.session_state['ir_loaded_align'] = bool(saved)

    if st.session_state.get('ir_loaded_align'):
        st.info('Existing alignment loaded — adjust and re-save to update.')

    # Copy a saved alignment from another dataset/session into the current one.
    other = alignments[~((alignments.get('ref_num') == sel_ref_num)
                         & (alignments.get('session_name') == tp_row['session_name'])
                         & (alignments.get('dataset_name') == tp_row['dataset_name']))] \
        if not alignments.empty else alignments
    if not other.empty:
        with st.expander('Copy alignment from another dataset'):
            copy_opts = {
                f"ref{int(r['ref_num'])}: {r['session_name']}/{r['dataset_name']}":
                    (int(r['ref_num']), r['session_name'], r['dataset_name'])
                for _, r in other.iterrows()}
            csel = st.selectbox('Source alignment', list(copy_opts.keys()), key='ir_copy_src')
            if st.button('Copy parameters', key='ir_copy_btn'):
                s_ref, s_sess, s_dset = copy_opts[csel]
                src = get_saved_alignment(subject_name, s_ref, s_sess, s_dset)
                _set_align_state(src, rw=rw, rh=rh)
                st.session_state['ir_loaded_align'] = True
                st.toast(f'Copied parameters from {csel}.')
                st.rerun()

    # Automatic match: vessel registration of the 2P image on the reference (analysis.twophoton_registration).
    # The result goes onto the canvas only; check the overlay and save with the button below.
    def _push_params(rotation, scale, transpose, ratio, ox, oy):
        p_ = st.session_state['ir_p']
        p_.update(ox=float(ox), oy=float(oy), rot=float(rotation), scale=float(scale),
                  transpose=bool(transpose), ratio=float(ratio))
        st.session_state['ir_rev'] = st.session_state.get('ir_rev', 0) + 1     # canvas takes it

    with st.expander('Automatic match (vessel registration)'):
        from ..twophoton_registration import (match_twophoton_alignment, twophoton_alignment_priors,
                                              load_field_planes, MARGIN_CONFIDENT)
        priors = twophoton_alignment_priors(subject_name, tp_row['session_name'], sel_ref_num)
        if priors:
            st.caption(f"Priors from {priors['n_fields']} other aligned field(s) of {subject_name}: "
                       f"rotation {priors['rotation']:.1f}°, transpose {int(priors['transpose'])}, "
                       f"ratio {priors['ratio']:.2f}; scale = nominal (um_per_pixel) × "
                       + (f"{priors['scale_ratio']:.2f}" if priors.get('scale_ratio') else 'the median scale')
                       + '. The search covers ± the rotation range and −20/+25 % of the scale.')
        else:
            st.caption(f'{subject_name} has no other aligned field on this reference: the current canvas '
                       'rotation, scale and transpose are the prior, so place the field roughly first.')
        ac1, ac2 = st.columns(2)
        use_canvas = ac1.checkbox('Use the canvas rotation / scale / transpose as the prior',
                                  value=priors is None, disabled=priors is None, key='ir_auto_canvas')
        rot_range = ac2.number_input('Rotation range (± degrees)', min_value=1.5, max_value=45.,
                                     value=12., step=1.5, key='ir_auto_rotrange')
        img_opts = {'The image on the canvas': None}
        if src_type == 'CellSegmentation projection':
            for pn in proj_names:
                img_opts[f'"{pn}" projection, average of all planes'] = pn
        default_img = next((i for i, v in enumerate(img_opts.values()) if v == 'mean'), 0)
        img_choice = st.selectbox('Image to match', list(img_opts), index=default_img, key='ir_auto_img')
        match_proj = img_opts[img_choice]
        if match_proj is None:
            st.caption('Matches the image on the canvas as one image (no per-plane check).')
        else:
            st.caption('Each plane is also matched on its own; they must agree for a confident match.')
        wide = st.checkbox('Wide scale search (−35/+50 % instead of −20/+25 %)', key='ir_auto_wide',
                           help='The scale prior assumes the image covers the 2P field at the zoom of this '
                                'dataset. For an image at another zoom, place it roughly on the canvas and '
                                'use the canvas as the prior.')
        seg_dims = get_seg_dims(subject_name, tp_row['session_name'], tp_row['dataset_name'])
        if match_proj is None and seg_dims and tuple(fit_img.shape[:2]) not in seg_dims:
            st.warning(f'This image is {fit_img.shape[0]} × {fit_img.shape[1]} px but the segmentation is '
                       + ' / '.join(f'{h} × {w}' for h, w in seg_dims) + ' px. CellSegmentationAtlas applies the '
                       'saved alignment to the segmentation, so it only places cells correctly when both images '
                       'cover the same field at the same pixel size (otherwise set a FOV offset or match a '
                       'projection).')
        if st.button('Find match', key='ir_auto_btn', type='primary'):
            planes, pset = [fit_img], None
            if match_proj is not None:
                try:
                    planes, pset = load_field_planes(
                        dict(subject_name=subject_name, session_name=tp_row['session_name'],
                             dataset_name=tp_row['dataset_name']),
                        cs_row['parameter_set_num'], match_proj)
                    if any(pl.shape != fit_img.shape for pl in planes):
                        planes = [fit_img]
                except Exception as exc:
                    st.warning(f'Could not load all planes ({exc}); matching the shown image only.')
                    planes = [fit_img]
            p0 = st.session_state['ir_p']
            over = (dict(rotation=p0['rot'], scale=p0['scale'], transpose=p0['transpose'], ratio=p0['ratio'])
                    if use_canvas or priors is None else {})
            res = None
            try:
                with st.spinner('Matching vessels (about 40 s)…'):
                    res = match_twophoton_alignment(
                        dict(subject_name=subject_name, session_name=tp_row['session_name'],
                             dataset_name=tp_row['dataset_name']),
                        ref_num=sel_ref_num, planes=planes, parameter_set_num=pset,
                        priors=None if use_canvas else priors, rotation_range=float(rot_range),
                        **(dict(scale_range=(0.65, 1.5)) if wide else {}), **over)
            except Exception as exc:
                st.error(f'Automatic match failed: {exc}')
            if res is not None:
                st.session_state['ir_auto'] = dict(scope=align_scope, res=res)
                _push_params(res['rotation'], res['scale'], res['transpose'], res['ratio'], *res['origin'])
                st.rerun()

        auto = st.session_state.get('ir_auto')
        if auto and auto['scope'] == align_scope:
            res = auto['res']
            msg = (f"rotation {res['rotation']:.2f}°, scale {res['scale']:.4f}, origin "
                   f"({res['origin'][0]:.1f}, {res['origin'][1]:.1f}) · NCC {res['ncc']:.3f}, margin "
                   f"{res['margin']:.3f} over the next peak, planes {res['planes_agree']}, "
                   f"{res['seconds']:.0f} s")
            if res['confident']:
                st.success('Confident match (on the canvas, not saved): ' + msg)
            else:
                why = []
                if res['margin'] < MARGIN_CONFIDENT:
                    why.append(f'margin < {MARGIN_CONFIDENT}')
                if res['plane_origins'] and res['planes_agree'].split(' of ')[0] != str(len(res['plane_origins'])):
                    why.append('planes disagree')
                if res.get('in_bounds') is False:
                    why.append("rotation/scale outside the mouse's other fields")
                if res.get('note'):
                    why.append(res['note'])
                st.warning('Weak match, check the vessels by eye (' + '; '.join(why) + '): ' + msg)
            if len(res['candidates']) > 1:
                cand = pd.DataFrame(res['candidates'], columns=['ncc', 'rotation', 'scale', 'origin_x', 'origin_y'])
                st.caption('Distinct candidates from the coarse grid (alternatives when the match is weak):')
                st.dataframe(cand.round(3))
                ci = st.selectbox('Candidate', list(cand.index), key='ir_auto_cand')
                if st.button('Put this candidate on the canvas', key='ir_auto_cand_btn'):
                    c = cand.loc[ci]
                    _push_params(c.rotation, c.scale, res['transpose'], res['ratio'], c.origin_x, c.origin_y)
                    st.rerun()

    # FOV offset — rows/cols dropped at the edge of the 2P segmentation output
    with st.expander('FOV offset (optional)'):
        st.caption('Row and column offset if the segmentation output is cropped relative to the raw 2P image.')
        fo1, fo2 = st.columns(2)
        fov_row_off = int(fo1.number_input('Row offset', min_value=0, key='ir_fov_row'))
        fov_col_off = int(fo2.number_input('Col offset', min_value=0, key='ir_fov_col'))
    fov_offset = (np.array([fov_row_off, fov_col_off], dtype=float)
                  if (fov_row_off or fov_col_off) else None)

    # The 2P image is placed, rotated, scaled and blended in the browser; the
    # parameters come back here when an edit ends (Save below writes them).
    if not image_canvas.available():
        st.warning('The alignment canvas needs Streamlit ≥ 1.51 (`st.components.v2`).')
        return
    st.write('**Alignment** (orange = 2P field of view)')
    p = st.session_state['ir_p']
    fh0, fw0 = fit_img.shape[:2]
    committed = image_canvas.overlay_canvas(
        key=f'ir_canvas_{align_scope}', ref_url=image_canvas.image_url(ref_img),
        ref_w=rw, ref_h=rh, fit_url=image_canvas.image_url(fit_img), fit_w=fw0, fit_h=fh0,
        params=p, rev=st.session_state['ir_rev'])
    if committed:
        p.update({k: committed[k] for k in p if committed.get(k) is not None})

    def alignment_row():
        return dict(subject_name=subject_name, ref_num=int(sel_ref_num),
                    session_name=tp_row['session_name'], dataset_name=tp_row['dataset_name'],
                    rotation=float(p['rot']), scale=float(p['scale']),
                    transpose=bool(p['transpose']), ratio=float(p['ratio']),
                    origin=np.array([p['ox'], p['oy']], dtype=float), fov_offset=fov_offset)

    def saved(_):
        get_2p_alignments.clear()
        get_saved_alignment.clear()
        st.session_state['ir_loaded_align'] = True
        st.toast(f"Saved alignment: {tp_row['session_name']}/{tp_row['dataset_name']}"
                 f" → ref_num={sel_ref_num}")
        st.rerun()

    _save_button('Save TwoPhotonReferenceAlignment', TwoPhotonReferenceAlignment,
                 alignment_row, 'ir_2p_save', saved)

    # Copy the alignment on the canvas to several other datasets (same reference),
    # e.g. the other recordings of one field. Rows are picked in the browser (the
    # table is in a form) and written when the button is pressed.
    targets = status[~((status['session_name'] == tp_row['session_name'])
                       & (status['dataset_name'] == tp_row['dataset_name']))].reset_index(drop=True)
    if targets.empty:
        return

    def copy_alignment(keys, delete_computed):
        """Write the canvas alignment to each (session, dataset) in ``keys``; the
        ones whose old alignment has computed rows wait for confirmation."""
        from ..utils import replace_row, DependentRowsError
        base = alignment_row()
        done, pending, notes, n_deleted = [], [], [], 0
        for s, d in keys:
            try:
                deleted = replace_row(TwoPhotonReferenceAlignment,
                                      dict(base, session_name=s, dataset_name=d),
                                      delete_computed=delete_computed)
                done.append(f'{s}/{d}')
                n_deleted += sum(x['n'] for x in deleted)
            except DependentRowsError as err:
                if err.manual:
                    notes.append(('error', f'Not copied to {s}/{d}: {err.describe()} (rows '
                                           'entered by hand are not deleted from here).'))
                else:
                    pending.append(((s, d), err))
            except Exception as exc:
                notes.append(('error', f'Not copied to {s}/{d}: {exc}'))
        if done:
            notes.insert(0, ('success', f'Copied the alignment to {_plural(len(done), "dataset")} '
                                        f'(ref {sel_ref_num}): ' + ', '.join(done) + '.'))
        if n_deleted:
            notes.append(('info', f'Deleted {_plural(n_deleted, "row")} computed from the old '
                                  'alignments. Populate them again to recompute them '
                                  '(CellSegmentationAtlas: **Populate** in the Cell Atlas tab).'))
        st.session_state['ir_copy_notes'] = dict(scope=align_scope, items=notes)
        st.session_state['ir_copy_pending'] = (
            dict(scope=align_scope, items=pending) if pending else None)
        if done:
            get_2p_alignments.clear()
            get_saved_alignment.clear()
            st.session_state['ir_copy_rev'] = st.session_state.get('ir_copy_rev', 0) + 1
        st.rerun()

    with st.expander('Copy this alignment to other datasets',
                     expanded=bool(st.session_state.get('ir_copy_pending'))):
        mag = tp_row.get('magnification')
        mag = 'n/a' if mag is None or not np.isfinite(mag) else f'{mag:g}'
        st.caption(f'Select the datasets (click the left edge of a row; shift-click for a range) '
                   f'and copy the alignment on the canvas, saved or not (rotation, scale, '
                   f'transpose, ratio, origin and FOV offset), to them as their ref {sel_ref_num} '
                   f'alignment. Their own alignments are replaced. Red rows have none yet; check '
                   f'that the magnification matches this dataset ({mag}).')
        with st.form('ir_copy_form', border=False):
            ev = st.dataframe(_style_status(targets), hide_index=True, on_select='rerun',
                              selection_mode='multi-row',
                              key=f"ir_copy_tbl_{st.session_state.get('ir_copy_rev', 0)}")
            go = st.form_submit_button('Copy to the selected datasets', type='primary')
        if go:
            st.session_state.pop('ir_copy_pending', None)
            picked = [i for i in (ev.selection or {}).get('rows', []) if i < len(targets)]
            if not picked:
                st.session_state['ir_copy_notes'] = dict(
                    scope=align_scope, items=[('warning', 'Select one or more rows first.')])
            else:
                copy_alignment([(targets.at[i, 'session_name'], targets.at[i, 'dataset_name'])
                                for i in picked], delete_computed=False)

        notes = st.session_state.get('ir_copy_notes')
        if notes and notes['scope'] == align_scope:      # not after a change of dataset
            for level, msg in notes['items']:
                getattr(st, level)(msg)

        pend = st.session_state.get('ir_copy_pending')
        if pend and pend['scope'] != align_scope:      # reference or dataset changed since
            st.session_state.pop('ir_copy_pending', None)
            pend = None
        if pend:
            n_rows = sum(err.n_computed for _, err in pend['items'])
            lines = '\n'.join(f'- {s}/{d}: {err.describe()}' for (s, d), err in pend['items'])
            with st.container(border=True):
                st.warning(f'These datasets already have an alignment, and rows were computed '
                           f'from it:\n\n{lines}\n\nCopying deletes those rows (they would be out '
                           f'of date); populate them again afterwards.')
                buttons = st.container(horizontal=True)
                if buttons.button(f'Delete {_plural(n_rows, "computed row")} and copy',
                                  type='primary', key='ir_copy_confirm'):
                    copy_alignment([k for k, _ in pend['items']], delete_computed=True)
                if buttons.button('Cancel', key='ir_copy_cancel'):
                    st.session_state.pop('ir_copy_pending', None)
                    st.rerun()
