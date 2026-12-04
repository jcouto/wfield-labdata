'''Automatic 2P -> widefield reference registration (vessel matching).

Finds the TwoPhotonReferenceAlignment parameters (rotation, scale, transpose, ratio, origin) that place a 2P mean
image on the mouse's widefield ImagingReference image, by matching the vessel shadows of both images.

Method:
- both images are high-pass filtered so the vessel pattern dominates; the reference is restricted to the window,
  the 2P image loses scan-edge columns/rows (bright or dark bands);
- the 2P image is warped at every rotation x scale of a grid around the priors, and the translation is the peak of
  the masked normalised cross-correlation (cv2.matchTemplate) against the reference; then two finer grids;
- a match is called confident when the best peak beats the best peak more than half a field away by
  MARGIN_CONFIDENT, every plane lands within PLANE_AGREE_PX of the combined image, and rotation/scale are inside
  the range of the mouse's other aligned fields. Weak matches can be far off; zoomed fields (magnification > 2)
  are too small on the reference to match.

Rotation, transpose and ratio priors come from the mouse's other aligned fields, and the scale prior from the
field's um_per_pixel times the mouse's usual (aligned scale / nominal scale) ratio. Without other aligned fields,
pass the priors by hand.

Functions
- register_twophoton_to_reference: images in, parameters out (no database access).
- twophoton_alignment_priors: the priors for a dataset from the mouse's other alignments.
- match_twophoton_alignment: everything from the database for one dataset; returns a TwoPhotonReferenceAlignment row
  (not inserted) together with the match quality.
'''
import numpy as np

from .utils import build_alignment_transform, warp_image

__all__ = ['register_twophoton_to_reference', 'twophoton_alignment_priors', 'match_twophoton_alignment',
           'load_field_planes', 'MARGIN_CONFIDENT', 'PLANE_AGREE_PX']

MARGIN_CONFIDENT = 0.15     # best NCC minus the best NCC more than half a field away
PLANE_AGREE_PX = 5.         # every plane's own best origin within this many reference px of the combined one


# ------------------------------------------------------------------ image preparation

def _highpass(im, s_lo, s_hi=0., mask=None):
    '''subtract a gaussian background (normalised convolution inside `mask`) and smooth lightly'''
    from scipy.ndimage import gaussian_filter
    im = np.asarray(im, np.float32)
    if mask is not None:
        w = gaussian_filter(mask.astype(np.float32), s_lo) + 1e-6
        bg = gaussian_filter(np.where(mask, im, 0), s_lo) / w
    else:
        bg = gaussian_filter(im, s_lo)
    x = im - bg
    if s_hi > 0:
        x = gaussian_filter(x, s_hi)
    return x


def _window_mask(ref, frac=0.25):
    '''the illuminated cranial window of the reference: smoothed image above 25 % of its 5-99 percentile range'''
    from scipy.ndimage import binary_fill_holes, gaussian_filter
    s = gaussian_filter(ref, 5)
    lo, hi = np.percentile(s, 5), np.percentile(s, 99)
    return binary_fill_holes(s > lo + frac * (hi - lo))


def _prepare_reference(ref, mask=None, s_lo=8., s_hi=0.7):
    ref = np.asarray(ref, np.float32)
    wm = _window_mask(ref) if mask is None else np.asarray(mask, bool)
    rh = np.where(wm, _highpass(ref, s_lo, s_hi, wm), 0).astype(np.float32)
    return rh, wm


def _edge_mask(im, hi=2.0, lo=0.4):
    '''False on scan-edge artefacts: whole columns/rows whose mean is > hi x or < lo x the median, grown by 5 px'''
    from scipy.ndimage import binary_dilation
    cp, rp = im.mean(0), im.mean(1)
    bc = (cp > hi * np.median(cp)) | (cp < lo * np.median(cp))
    br = (rp > hi * np.median(rp)) | (rp < lo * np.median(rp))
    bc = binary_dilation(bc, iterations=5)
    br = binary_dilation(br, iterations=5)
    return ~(bc[None, :] | br[:, None])


def _template(im, transpose, rotation, scale, ratio=1., s_lo=8., s_hi=0.7):
    '''the 2P image warped at (rotation, scale) into a square canvas centred on the field centre, high-passed.
    Returns (template, mask, T) with T the canvas size: a template top-left at (x, y) means origin (x + T/2, y + T/2)'''
    from scipy.ndimage import binary_erosion, gaussian_filter
    good = _edge_mask(im)
    im = np.where(good, im, np.median(im[good]))
    x = im.T if transpose else im
    g = good.T if transpose else good
    fh, fw = x.shape
    x = gaussian_filter(x, max(0.25 / scale, 0.5))                 # anti-alias before shrinking
    diag = int(np.ceil(np.hypot(fw * scale * ratio, fh * scale))) + 4
    T = diag + (diag % 2 == 0)
    M = build_alignment_transform(fw, fh, rotation, scale, ratio, T / 2., T / 2.)
    w = warp_image(x, M, (T, T))
    msk = binary_erosion(warp_image(g.astype(float), M, (T, T)) > 0.999, iterations=1)
    wh = np.where(msk, _highpass(w, s_lo, s_hi, msk), 0).astype(np.float32)
    return wh, msk.astype(np.uint8), T


def _match(rh, tm, msk):
    import cv2
    r = cv2.matchTemplate(rh, tm, cv2.TM_CCOEFF_NORMED, mask=msk)
    r[~np.isfinite(r)] = -1
    return r


def _best(rh, valid, im, transpose, rotation, scale, ratio):
    tm, msk, T = _template(im, transpose, rotation, scale, ratio)
    r = _match(rh, tm, msk)
    H, W = r.shape
    r = np.where(valid[T // 2:T // 2 + H, T // 2:T // 2 + W], r, -1)
    y, x = np.unravel_index(np.argmax(r), r.shape)
    return float(r[y, x]), x + T / 2., y + T / 2., r, T


def _search(rh, valid, im, transpose, rotations, scales, ratio):
    out, best = [], (-2, None)
    for sc in scales:
        for rot in rotations:
            ncc, ox, oy, r, T = _best(rh, valid, im, transpose, rot, sc, ratio)
            out.append((ncc, float(rot), float(sc), ox, oy))
            if ncc > best[0]:
                best = (ncc, (r, T))
    return sorted(out, reverse=True), best[1]


def _second_peak(r, T, ox, oy, exclude):
    '''best NCC more than `exclude` reference px away from (ox, oy)'''
    H, W = r.shape
    yy, xx = np.ogrid[:H, :W]
    r2 = np.where(np.hypot(xx + T / 2. - ox, yy + T / 2. - oy) > exclude, r, -1)
    j = np.unravel_index(np.argmax(r2), r2.shape)
    return float(r2[j]), (j[1] + T / 2., j[0] + T / 2.)


def _normalise_planes(planes):
    planes = [np.asarray(p, np.float32) for p in planes]
    return [p / np.median(p) for p in planes]


# ------------------------------------------------------------------ registration (no database)

def register_twophoton_to_reference(image, ref_image, scale, rotation=0., transpose=False, ratio=1.,
                                    rotation_range=12., rotation_step=1.5, scale_range=(0.80, 1.25),
                                    scale_step=0.05, planes=None, ref_mask=None, valid_erode=20,
                                    rotation_bounds=None, scale_bounds=None, n_candidates=5, verbose=False):
    '''Place a 2P image on a widefield reference image by vessel matching.

    Parameters
    ----------
    image : 2D array
        The 2P image (rows x cols, before any transpose), e.g. the mean projection averaged over planes.
    ref_image : 2D array
        The widefield ImagingReference image.
    scale : float
        Prior for the scale (reference px per 2P px). Searched over `scale * scale_range`.
    rotation : float
        Prior for the rotation (degrees); searched over +- `rotation_range` in `rotation_step` steps.
    transpose, ratio : bool, float
        Fixed (not searched): take them from the mouse's other aligned fields.
    planes : list of 2D arrays, optional
        The individual planes (same shape as `image`). Each is matched at the final rotation/scale; they must agree.
    ref_mask : 2D bool array, optional
        The usable part of the reference. Default: the illuminated window, found by threshold.
    valid_erode : int
        Origins closer than this to the window edge are not allowed.
    rotation_bounds, scale_bounds : (min, max), optional
        The range of the mouse's other aligned fields; a result outside it is not called confident.

    Returns
    -------
    dict with rotation, scale, transpose, ratio, origin (x, y reference px), ncc, second (best NCC more than half a
    field away), margin (ncc - second), planes_agree, plane_spread_px, plane_origins, in_bounds, confident,
    candidates (up to `n_candidates` distinct (ncc, rotation, scale, x, y) from the coarse grid) and seconds.
    '''
    import time
    from scipy.ndimage import binary_erosion
    t0 = time.time()
    im = np.asarray(image, np.float32)
    im = im / np.median(im)
    rh, wm = _prepare_reference(ref_image, ref_mask)
    valid = binary_erosion(wm, iterations=valid_erode) if valid_erode > 0 else wm
    rots = np.arange(rotation - rotation_range, rotation + rotation_range + 1e-6, rotation_step)
    scs = scale * np.arange(scale_range[0], scale_range[1] + 1e-6, scale_step)
    coarse, _ = _search(rh, valid, im, transpose, rots, scs, ratio)
    ncc, rot, sc, ox, oy = coarse[0]
    if verbose:
        print(f'coarse: ncc {ncc:.3f} rotation {rot:.1f} scale {sc:.4f} origin ({ox:.1f}, {oy:.1f})', flush=True)
    # two refinements around the best coarse point
    for drot, dsc in ((1.0, 0.04), (0.4, 0.01)):
        res, best = _search(rh, valid, im, transpose, rot + np.linspace(-drot, drot, 5),
                            sc + np.linspace(-dsc * sc, dsc * sc, 5), ratio)
        ncc, rot, sc, ox, oy = res[0]
    r, T = best
    field_px = sc * min(im.shape)
    second, second_xy = _second_peak(r, T, ox, oy, exclude=field_px / 2.)
    # each plane on its own at the final rotation/scale
    plane_origins = []
    if planes is not None and len(planes) > 1:
        for p in _normalise_planes(planes):
            pn, px, py, _, _ = _best(rh, valid, p, transpose, rot, sc, ratio)
            plane_origins.append((pn, px, py))
    spread = max((np.hypot(px - ox, py - oy) for _, px, py in plane_origins), default=0.)
    agree = sum(np.hypot(px - ox, py - oy) <= PLANE_AGREE_PX for _, px, py in plane_origins)
    # distinct candidates of the coarse grid (alternatives to look at when the match is weak)
    cands = []
    for q in coarse:
        if all(np.hypot(q[3] - c[3], q[4] - c[4]) > field_px / 2. for c in cands):
            cands.append(q)
        if len(cands) == n_candidates:
            break
    in_bounds = None
    if rotation_bounds is not None and scale_bounds is not None:
        in_bounds = bool(rotation_bounds[0] - rotation_step <= rot <= rotation_bounds[1] + rotation_step
                         and scale_bounds[0] * 0.95 <= sc <= scale_bounds[1] * 1.05)
    margin = ncc - second
    confident = bool(margin >= MARGIN_CONFIDENT and (not plane_origins or agree == len(plane_origins))
                     and in_bounds is not False)
    out = dict(rotation=float(rot), scale=float(sc), transpose=bool(transpose), ratio=float(ratio),
               origin=(float(ox), float(oy)), ncc=float(ncc), second=float(second),
               second_origin=tuple(map(float, second_xy)), margin=float(margin), field_px=float(field_px),
               planes_agree=f'{agree} of {len(plane_origins)}' if plane_origins else 'single image',
               plane_spread_px=float(spread), plane_origins=plane_origins, in_bounds=in_bounds,
               confident=confident, candidates=[tuple(map(float, q)) for q in cands],
               seconds=round(time.time() - t0, 1))
    if verbose:
        print({k: v for k, v in out.items() if k not in ('candidates', 'plane_origins')}, flush=True)
    return out


# ------------------------------------------------------------------ database helpers

def _um_per_pixel(key):
    from labdata.schema import TwoPhoton
    rows = (TwoPhoton & key).fetch('um_per_pixel', 'magnification', as_dict=True)
    if not rows or rows[0]['um_per_pixel'] is None:
        return None, (rows[0]['magnification'] if rows else None)
    return float(np.ravel(rows[0]['um_per_pixel'])[0]), rows[0]['magnification']


def _reference_mm_per_px(subject_name, ref_num):
    '''mm per reference-image pixel, from the WidefieldAtlasTransform of the reference's widefield dataset'''
    from .pluginschema import ImagingReference, WidefieldAtlasTransform
    ir = (ImagingReference & dict(subject_name=subject_name, ref_num=ref_num)).fetch1()
    xf = WidefieldAtlasTransform & dict(subject_name=subject_name, session_name=ir['ref_session'],
                                        dataset_name=ir['ref_dataset'])
    if not len(xf):
        return None
    k = xf.fetch('KEY', limit=1)[0]
    M = np.asarray((WidefieldAtlasTransform & k).get_transform())          # atlas mm -> reference px
    return 1. / np.sqrt(abs(np.linalg.det(M[:2, :2])))


def twophoton_alignment_priors(subject_name, session_name, ref_num=0, max_magnification=2.0):
    '''Priors for a new alignment from the mouse's other TwoPhotonReferenceAlignment rows (other sessions, same
    ref_num, magnification <= max_magnification, one row per session).

    Returns dict(rotation, transpose, ratio, scale_ratio, rotation_bounds, scale_ratio_bounds, n_fields, sessions)
    or None when the mouse has no other aligned field. scale_ratio = hand scale / nominal scale (um_per_pixel / mm
    per reference px), so the scale prior for a field is scale_ratio * its nominal scale.'''
    import pandas as pd
    from .pluginschema import TwoPhotonReferenceAlignment
    rows = pd.DataFrame((TwoPhotonReferenceAlignment & dict(subject_name=subject_name, ref_num=ref_num)
                         & f'session_name != "{session_name}"').fetch(as_dict=True))
    if rows.empty:
        return None
    rows = rows.drop_duplicates('session_name').reset_index(drop=True)
    mm_px = _reference_mm_per_px(subject_name, ref_num)
    nominal, keep = [], []
    for r in rows.itertuples():
        umpp, mag = _um_per_pixel(dict(subject_name=subject_name, session_name=r.session_name,
                                       dataset_name=r.dataset_name))
        if mag is not None and mag > max_magnification:
            keep.append(False); nominal.append(np.nan); continue
        keep.append(True)
        nominal.append(umpp / 1000. / mm_px if (umpp and mm_px) else np.nan)
    rows['nominal'] = nominal
    rows = rows[np.asarray(keep)]
    if rows.empty:
        return None
    sr = (rows['scale'] / rows['nominal']).dropna()
    return dict(rotation=float(rows['rotation'].median()), transpose=bool(int(rows['transpose'].median())),
                ratio=float(rows['ratio'].median()),
                scale_ratio=float(sr.median()) if len(sr) else None,
                scale=float(rows['scale'].median()),
                rotation_bounds=(float(rows['rotation'].min()), float(rows['rotation'].max())),
                scale_ratio_bounds=(float(sr.min()), float(sr.max())) if len(sr) else None,
                n_fields=len(rows), sessions=list(rows.session_name))


def load_field_planes(key, parameter_set_num=None, proj_name='mean'):
    '''the CellSegmentation projection of every plane of a dataset (the latest parameter set by default)'''
    from labdata.schema import CellSegmentation
    k = {f: key[f] for f in ('subject_name', 'session_name', 'dataset_name')}
    if parameter_set_num is None:
        sets = (CellSegmentation & k).fetch('parameter_set_num')
        if not len(sets):
            raise ValueError(f'no CellSegmentation for {k}')
        parameter_set_num = int(np.max(sets))
    rows = (CellSegmentation.Projection & dict(k, parameter_set_num=parameter_set_num)
            & dict(proj_name=proj_name)).fetch('plane_num', 'proj_im', order_by='plane_num', as_dict=True)
    if not rows:
        raise ValueError(f'no "{proj_name}" projection for {k}, parameter set {parameter_set_num}')
    return [np.squeeze(np.asarray(r['proj_im'], np.float32)) for r in rows], parameter_set_num


def match_twophoton_alignment(key, ref_num=0, parameter_set_num=None, proj_name='mean', planes=None,
                              priors=None, rotation=None, scale=None, transpose=None, ratio=None,
                              wide_scale_range=(0.65, 1.5), verbose=False, **kwargs):
    '''Find the TwoPhotonReferenceAlignment for one 2P dataset from the database. Nothing is inserted.

    The 2P image is the mean over planes of the CellSegmentation `proj_name` projection (each plane divided by its
    median); pass `planes` to use other images. Priors come from twophoton_alignment_priors unless given; any of
    rotation / scale / transpose / ratio overrides the prior. Without a um_per_pixel the scale is searched over
    `wide_scale_range` around the mouse's median scale.

    Returns the dict of register_twophoton_to_reference plus 'row' (a TwoPhotonReferenceAlignment row ready to
    insert, fov_offset NULL), 'priors' and 'parameter_set_num'. Check the overlay before inserting: a result with
    confident=False needs a person.'''
    k = {f: key[f] for f in ('subject_name', 'session_name', 'dataset_name')}
    from .pluginschema import ImagingReference
    ref = np.squeeze(np.asarray((ImagingReference & dict(subject_name=k['subject_name'], ref_num=ref_num)
                                 ).fetch1('ref_image'))).astype(np.float32)
    if ref.ndim == 3:
        ref = ref[0]
    if planes is None:
        planes, parameter_set_num = load_field_planes(k, parameter_set_num, proj_name)
    image = np.mean(_normalise_planes(planes), 0)
    if priors is None:
        priors = twophoton_alignment_priors(k['subject_name'], k['session_name'], ref_num)
    if priors is None and None in (rotation, scale, transpose):
        raise ValueError(f'{k["subject_name"]} has no other aligned field for ref_num {ref_num}: '
                         'pass rotation, scale and transpose')
    pr = priors or {}
    umpp, mag = _um_per_pixel(k)
    mm_px = _reference_mm_per_px(k['subject_name'], ref_num)
    nominal = umpp / 1000. / mm_px if (umpp and mm_px) else None
    scale_range = kwargs.pop('scale_range', None)
    if scale is None:
        if nominal is not None and pr.get('scale_ratio'):
            scale = pr['scale_ratio'] * nominal
        else:                                             # no calibration: wide search around the mouse's median
            scale = pr['scale']
            scale_range = scale_range or wide_scale_range
    scale_bounds = None
    if nominal is not None and pr.get('scale_ratio_bounds'):
        scale_bounds = tuple(b * nominal for b in pr['scale_ratio_bounds'])
    res = register_twophoton_to_reference(
        image, ref, scale=scale,
        rotation=pr.get('rotation', 0.) if rotation is None else rotation,
        transpose=pr.get('transpose', False) if transpose is None else transpose,
        ratio=pr.get('ratio', 1.) if ratio is None else ratio,
        planes=planes, rotation_bounds=pr.get('rotation_bounds'), scale_bounds=scale_bounds,
        verbose=verbose, **(dict(scale_range=scale_range) if scale_range else {}), **kwargs)
    if mag is not None and mag > 2.0:
        res['confident'] = False
        res['note'] = f'magnification {mag}: zoomed fields are too small on the reference to match reliably'
    res.update(priors=priors, parameter_set_num=parameter_set_num, nominal_scale=nominal,
               row=dict(k, ref_num=int(ref_num), rotation=res['rotation'], scale=res['scale'],
                        transpose=res['transpose'], ratio=res['ratio'],
                        origin=np.array(res['origin'], dtype=float), fov_offset=None))
    return res
