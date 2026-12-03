import numpy as np
import pandas as pd
import streamlit as st

from . import image_canvas
from .common import (_normalize_image, _to_base64, _altair_image,
                     _tab_cache_factory, _refresh_button)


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

            if st.button('Save as ImagingReference', type='primary', key='ir_save'):
                try:
                    ImagingReference.insert1(dict(
                        subject_name=subject_name,
                        ref_num=int(ref_num),
                        ref_session=rsess,
                        ref_dataset=rdset,
                        ref_image=raw_ref.astype(np.uint16),
                    ), replace=True)
                    get_imaging_refs.clear()
                    get_stored_ref_image.clear()
                    st.success(f'Saved ImagingReference ref_num={ref_num} '
                               f'({rsess} / {rdset})')
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))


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
                'session_name', 'dataset_name', 'n_planes', 'n_channels', as_dict=True))
        except Exception:
            return []

    alignments = get_2p_alignments(subject_name)
    if not alignments.empty:
        st.dataframe(alignments, hide_index=True)

    tp_sessions = get_tp_sessions(subject_name)
    if not tp_sessions:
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

    tp_labels = [f"{r['session_name']} / {r['dataset_name']}" for r in tp_sessions]
    sel_tp_lbl = col_tp.selectbox('TwoPhoton dataset', tp_labels, key='ir_tp_sel')
    tp_row = tp_sessions[tp_labels.index(sel_tp_lbl)]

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

    src_type = st.radio('Image source', ['File from DataFiles', 'CellSegmentation projection'],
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
        st.caption(f'CellSegmentation projection: plane={sel_plane}, proj={sel_proj}, '
                   f'shape={fit_img.shape[0]} rows × {fit_img.shape[1]} cols')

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

    if st.button('Save TwoPhotonReferenceAlignment', type='primary', key='ir_2p_save'):
        try:
            TwoPhotonReferenceAlignment.insert1(dict(
                subject_name=subject_name,
                ref_num=int(sel_ref_num),
                session_name=tp_row['session_name'],
                dataset_name=tp_row['dataset_name'],
                rotation=float(p['rot']),
                scale=float(p['scale']),
                transpose=bool(p['transpose']),
                ratio=float(p['ratio']),
                origin=np.array([p['ox'], p['oy']], dtype=float),
                fov_offset=fov_offset,
            ), replace=True)
            get_2p_alignments.clear()
            get_saved_alignment.clear()
            st.session_state['ir_loaded_align'] = True
            st.toast(f"Saved alignment: {tp_row['session_name']}/{tp_row['dataset_name']}"
                     f" → ref_num={sel_ref_num}")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
