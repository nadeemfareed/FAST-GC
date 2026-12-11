"""FAST_CDM: the Canopy Depth Model, a 3-band replacement for a plain canopy height model (CHM) that a single
top-of-canopy surface throws away -- how tall a tree is, how deep its live crown is, and how far its crown base
clears the ground, stacked as one multi-channel raster so all three read together in one view in QGIS (band 1
alone still looks exactly like a normal CHM, for anything that only wants that).

Bands (all heights in metres above ground, north-up grid, each filled across the tree's whole crown footprint
-- not just a single pixel or a narrow stem disc -- so the three bands genuinely overlay as one picture):
  1 canopy_top    top-of-crown height, capped per-tree at the 99th percentile of that tree's own returns --
                   one stray high return should not set a whole crown's height; see _tree_p99_cap() below)
  2 canopy_depth  canopy_top - clear_base: the vertical extent of the live crown itself
  3 clear_base    height of the crown base above the ground: how far the live crown clears the ground below it
canopy_top = canopy_depth + clear_base by construction, so any one band can be read off the other two. Ground
elevation itself is not duplicated here -- it is already the run's own FAST_DEM product. Also written:
``*_cdm_treeid.tif`` (tree id per cell, for linking to the tree table), ``*_cdm_crownwidth.tif`` (height of the
tree's widest crown section, written over that section's own footprint) and ``*_cdm_widthlength.tif`` (each
tree's crown width-to-length ratio -- its widest diameter divided by its own crown depth -- painted across its
whole footprint: a slender, narrow-crowned tree reads low, a short, broad-crowned one reads high, independent of
how tall the tree actually is).

``to_rgb()`` turns these into an actual colour picture (see its own docstring) rather than three numbers a
person has to mentally combine: the problem with just min/max-stretching each band into its own R/G/B channel is
that two trees of the *same height* with a very different crown-depth/clear-base split (a tree whose crown goes
almost to the ground vs. one with a long bare bole and a shallow crown way up top) would come out as barely
distinguishable shades of the same colour, since all three raw channels move together with height. Encoding
structure in hue instead of brightness is the same trick an RGB-D depth camera's colourised depth map, a
bathymetric/hypsometric tint map, or a medical diffusion-tensor-imaging colour-by-direction map all use for the
same reason: hue separates categorically different things far better than brightness alone does, which is why a
flat linear per-band stretch does not actually "read" as structure the way this does.

The composite is also a genuine, quantitatively exact data product, not just a picture -- the same way a
calibrated depth camera's or a CT scanner's output is a measurement, not merely an image:

* ``to_rgb()`` encodes each physical quantity with a FIXED, documented linear (affine) map -- ``CAL_HEIGHT_MAX``,
  ``CAL_RATIO_MAX`` and the fixed ``hue_range`` below -- instead of the common remote-sensing habit of stretching
  each band to that scene's own 2nd/98th percentile. A fixed calibration is what makes a pixel value mean the
  *same physical thing* in every plot's RGB file, exactly as a depth camera ships with one fixed depth range
  rather than re-normalising per frame; a per-scene stretch would make the same real height render as a
  different brightness in a sparse plot than in a dense one, which breaks any cross-plot quantitative use.
* ``decode_rgb()`` is the exact inverse -- it recovers ``canopy_top``, ``canopy_depth``, ``clear_base`` and the
  crown width:length ratio straight back out of an RGB file's own pixel values plus the calibration constants
  that ``to_rgb()`` also writes into the file's tags (so a reader needs neither this module's source nor to know
  what wrote the file -- the numbers are self-describing). Lossy only to the uint8 quantisation step itself
  (~``CAL_HEIGHT_MAX / 255`` worst case per channel).
* ``plot_metrics_from_rgb()`` aggregates those decoded fields straight from the published RGB file -- height,
  clear-base height and canopy volume, at the whole-plot level or split per tree via the companion tree-id
  raster -- with no need to go back to the original point cloud or the raw CDM bands at all.
* ``resample()`` changes the raster's cell size the mathematically correct way: decode to physical units,
  resample THOSE, then re-encode -- never resample the RGB bytes directly, since the HSV encode/decode is a
  non-linear, piecewise map for which interpolate-then-decode and decode-then-interpolate do not commute.
  Downsampling additionally applies a Gaussian low-pass pre-filter sized to the new cell size before decimating,
  per the Nyquist-Shannon sampling theorem's requirement that a signal be band-limited below the new, coarser
  Nyquist frequency before resampling, or finer detail aliases into spurious texture instead of just vanishing.

Needs numpy, rasterio and shapely (all in the FAST-GC engine environment)."""
import importlib.util
from pathlib import Path

import numpy as np

NODATA = -9999.0
BANDS = ("canopy_top", "canopy_depth", "clear_base")

# Fixed calibration for the RGB composite (to_rgb() / decode_rgb() / resample()). Unlike a per-scene percentile
# stretch, these numbers are the SAME in every plot's file -- a pixel value means the same physical thing
# everywhere, the way a depth camera or a CT scanner ships with one fixed calibration range rather than
# re-normalising per frame. They are also written into every RGB file's own tags, so a reader can decode a file
# correctly even without this exact module version.
CAL_HEIGHT_MAX = 70.0      # m; linear ceiling canopy_top maps onto Value=1.0 (clipped above this)
CAL_RATIO_MAX = 3.0        # crown width:length ceiling Saturation=1.0 (clipped above this)
V_FLOOR = 0.15             # Value floor so a real "very short tree" pixel != literal black (reserved for nodata)
S_FLOOR = 0.25             # Saturation floor, same reasoning
HUE_RANGE = (30.0, 130.0)  # degrees; brown/tan (shallow crown fraction, a leggier-looking tree) through deep
                           # green (crown depth ~= full height, a fuller-looking one) -- a real forestry quantity
                           # (crown ratio) mapped onto colours that read as vegetation at every value, instead of
                           # the old (0, 240) range's full rainbow sweep, which put the deepest-crowned trees at
                           # blue/violet -- exact, monotonic and non-circular either way (still off the 240-360
                           # wrap), just chosen for visual harmony this time, not only for being decodable


def _tree_p99_cap(tree, h):
    """{tree id: 99th-percentile height among THAT TREE'S OWN points} -- a robust stand-in for the tree's true
    top, used to cap the per-cell raster surface below rather than to replace it outright (see ``build()``'s
    use of this). A per-CELL percentile cannot catch a single noise return that happens to land alone in its own
    grid cell (there is nothing else in that cell to outrank it), which is the common case for a sparse ALS
    collection -- a stray high point almost never shares a cell with enough of its neighbours for a per-cell
    percentile to see past it. Computed per-tree instead, across every one of that tree's own returns regardless
    of which cell they fall in, a single wild point is reliably outside its own tree's 99th percentile and gets
    capped down to a realistic top, while real local canopy texture -- which by construction sits below the
    99th percentile almost everywhere -- passes through unaffected. This is the same reasoning behind the common
    practice of reporting P95/P98 in place of a literal max when estimating tree height from ALS returns."""
    out = {}
    for k in np.unique(tree):
        hk = h[tree == k]
        if len(hk):
            out[k] = float(np.percentile(hk, 99))
    return out


def _get_dynload():
    """``_dynload``, however this module got loaded: a real relative import when running inside the
    fastgc_gis package, or a direct file load when loaded standalone via ``_dynload.load()`` itself
    (as ``treewave_product.py`` does for the CDM product), where a relative import has no parent
    package to resolve against and raises ImportError."""
    try:
        from . import _dynload
        return _dynload
    except ImportError:
        spec = importlib.util.spec_from_file_location("_dynload", str(Path(__file__).parent / "_dynload.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _load_metrics():
    return _get_dynload().load(Path(__file__).parent, "treemetrics")


def build(x, y, h, tree, out_tif, res=1.0, crs=None, min_pts=8):
    """Write the CDM for the tree points (x, y, h = height above ground, tree id; 0 = none). Returns the paths."""
    import rasterio
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import MultiPoint, Point
    tm = _load_metrics()
    keep = tree > 0
    if not keep.any():
        raise ValueError("no trees")
    x, y, h, tree = x[keep], y[keep], h[keep], tree[keep]
    res = float(res)
    x0, y1 = float(x.min()) - res, float(y.max()) + res
    nx = int(np.ceil((x.max() + res - x0) / res)) + 1
    ny = int(np.ceil((y1 - (y.min() - res)) / res)) + 1
    tr = from_origin(x0, y1, res, res)
    ci = np.clip(((x - x0) / res).astype(np.int64), 0, nx - 1)
    ri = np.clip(((y1 - y) / res).astype(np.int64), 0, ny - 1)
    top = np.full((ny, nx), NODATA, np.float32)
    ids = np.zeros((ny, nx), np.int32)
    flat = ri * nx + ci
    order = np.argsort(h, kind="stable")                        # the highest point of a cell decides its tree --
    tf = top.reshape(-1); idf = ids.reshape(-1)                  # the real crown surface shape, point for point
    tf[flat[order]] = h[order]; idf[flat[order]] = tree[order]
    p99_cap = _tree_p99_cap(tree, h)                             # robust per-tree top, used to clip below
    for k, cap in p99_cap.items():                               # a lone noise point sitting alone in its own
        m = (ids == k) & (top != NODATA) & (top > cap)           # cell survives the per-cell max above but gets
        top[m] = cap                                             # capped here against its own tree's p99
    base_disc = np.full((ny, nx), NODATA, np.float32)      # a small disc at the stem per tree, just to read a
    width = np.full((ny, nx), NODATA, np.float32)          # per-tree clear_base scalar off of below -- the clear_base
    tree_diam = {}                                         # BAND ITSELF is filled across the whole crown footprint
    for k in np.unique(tree):                              # further down, once each tree's single base height is known
        m = tree == k
        if m.sum() < min_pts:
            continue
        xs, ys, hs_ = x[m], y[m], h[m]
        hz, sg, pp, cc = tm.crown_profile(xs, ys, hs_, with_centers=True)
        if len(hz) < 3:
            continue
        # widest section: the slice with the largest fitted width (and its neighbours), as a convex footprint
        iw = int(np.argmax(sg))
        tree_diam[k] = 2.0 * float(sg[iw])                 # crown diameter estimate, for the width:length ratio
        sl = (hs_ >= hz[iw] - 1.0) & (hs_ <= hz[iw] + 1.0)
        if sl.sum() >= 3:
            try:
                g = MultiPoint(np.column_stack([xs[sl], ys[sl]])).convex_hull.buffer(res / 2.0)
                a = rasterize([(g, 1)], out_shape=(ny, nx), transform=tr, fill=0, dtype="uint8", all_touched=True).astype(bool)
                width[a & (width == NODATA)] = float(hz[iw])
            except Exception:  # nosec B110 -- best-effort width fill; one bad slice must not abort the raster (noqa: BLE001)
                pass
        # base / stem footprint: the narrow plateau (or the lowest crown slices when no stem is seen) -- just
        # enough of a footprint to read one representative base height per tree off of, below
        narrow = sg < 0.35 * float(sg.max())
        kfirst = int(np.argmin(narrow)) if narrow.any() and not narrow.all() else 0
        stem = bool(narrow[0]) and kfirst > 0
        cb = float(hz[kfirst] - 0.5) if stem else float(hz[0] - 0.5)
        centre = cc[:kfirst].mean(axis=0) if stem else cc[:2].mean(axis=0)
        rad = max(res / 2.0, float(sg[0]) if stem else res / 2.0)
        a = rasterize([(Point(float(centre[0]), float(centre[1])).buffer(rad), 1)], out_shape=(ny, nx), transform=tr,
                      fill=0, dtype="uint8", all_touched=True).astype(bool)
        base_disc[a & (base_disc == NODATA)] = max(cb, 0.0)
    # close holes inside each crown footprint with the nearest top height of the same tree
    from scipy import ndimage as ndi
    for k in np.unique(ids[ids > 0]):
        mk = tree == k
        if mk.sum() < 3:
            continue
        try:
            hull = MultiPoint(np.column_stack([x[mk], y[mk]])).convex_hull.buffer(res / 2.0)
            fp = rasterize([(hull, 1)], out_shape=(ny, nx), transform=tr, fill=0, dtype="uint8", all_touched=True).astype(bool)
        except Exception:  # nosec B112 -- best-effort hole-fill per tree; a degenerate hull just skips that tree (noqa: BLE001)
            continue
        have = (ids == k) & (top != NODATA)
        free = fp & ~have & (ids == 0)
        if not free.any() or not have.any():
            continue
        rr, cc = np.nonzero(fp)
        r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
        hv = have[r0:r1, c0:c1]
        _d, (ir, ic) = ndi.distance_transform_edt(~hv, return_indices=True)
        fr = free[r0:r1, c0:c1]
        sub_top = top[r0:r1, c0:c1]; sub_ids = ids[r0:r1, c0:c1]
        sub_top[fr] = sub_top[ir[fr], ic[fr]]; sub_ids[fr] = k
    # one representative clear_base height per tree (the min of its own small stem-disc readings above), then
    # painted across that tree's WHOLE crown footprint -- not just the narrow disc it was read from -- so
    # clear_base lines up cell-for-cell with canopy_top and the two genuinely overlay as one multi-channel raster,
    # the same way canopy_depth below already has to.
    tree_base = {}
    for k in np.unique(ids[ids > 0]):
        b = base_disc[(ids == k) & (base_disc != NODATA)]
        tree_base[k] = float(b.min()) if len(b) else None
    clear_base = np.full((ny, nx), NODATA, np.float32)
    depth = np.full((ny, nx), NODATA, np.float32)
    ratio = np.full((ny, nx), NODATA, np.float32)          # crown width:length ratio, painted per tree below
    for k, b in tree_base.items():
        if b is None:
            continue
        m = (ids == k) & (top != NODATA)
        clear_base[m] = b
        depth[m] = np.maximum(top[m] - b, 0.0)             # canopy_top - clear_base, by construction
        diam = tree_diam.get(k)
        if diam is not None and m.any():
            length = float(depth[m].max())                 # depth[m] was just filled above, so this is safe
            ratio[m] = diam / max(length, 0.5)             # width:length -- low = slender, high = short/broad
    prof = dict(driver="GTiff", height=ny, width=nx, transform=tr, crs=crs, nodata=NODATA, dtype="float32",
                compress="deflate")
    out = Path(out_tif)
    with rasterio.open(out, "w", count=3, **prof) as dst:
        for i, (arr, name) in enumerate(zip((top, depth, clear_base), BANDS), 1):
            dst.write(arr.astype(np.float32), i)
            dst.set_band_description(i, name)
        dst.update_tags(layers=",".join(BANDS), units="m above ground",
                         note="canopy_top = canopy_depth + clear_base")
    ip = out.with_name(out.stem + "_treeid.tif")
    p2 = dict(prof, dtype="int32", nodata=0)
    with rasterio.open(ip, "w", count=1, **p2) as dst:
        dst.write(ids, 1); dst.set_band_description(1, "tree_id")
    wp = out.with_name(out.stem + "_crownwidth.tif")
    with rasterio.open(wp, "w", count=1, **prof) as dst:
        dst.write(width.astype(np.float32), 1); dst.set_band_description(1, "crown_width_height")
    rp = out.with_name(out.stem + "_widthlength.tif")
    with rasterio.open(rp, "w", count=1, **prof) as dst:
        dst.write(ratio.astype(np.float32), 1); dst.set_band_description(1, "crown_width_to_length_ratio")
    rgb_path = None
    try:
        rgb_path = to_rgb(str(out), str(rp), str(out.with_name(out.stem + "_rgb.tif")))
    except Exception:                                      # noqa: BLE001  the composite is a convenience view,
        rgb_path = None                                     # never let it fail the actual data outputs
    paths = [str(out), str(ip), str(wp), str(rp)]
    if rgb_path:
        paths.append(rgb_path)
    return paths


def _hsv_to_rgb(h_deg, s, v):
    """Vectorized HSV -> RGB. ``h_deg`` in degrees (any range, wrapped mod 360), ``s`` and ``v`` in [0, 1], all
    same-shaped numpy arrays. Returns (r, g, b), each in [0, 1]."""
    h = (np.mod(h_deg, 360.0) / 60.0).astype(np.float32)
    i = np.floor(h).astype(np.int64) % 6
    f = h - np.floor(h)
    p = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))
    conds = [i == 0, i == 1, i == 2, i == 3, i == 4, i == 5]
    r = np.select(conds, [v, q, p, p, t, v])
    g = np.select(conds, [t, v, v, q, p, p])
    b = np.select(conds, [p, p, t, v, v, q])
    return r, g, b


def _rgb_to_hsv(r, g, b):
    """Vectorized RGB -> HSV, the exact inverse of ``_hsv_to_rgb``. ``r``, ``g``, ``b`` each in [0, 1]. Returns
    (h_deg in [0, 360), s, v), all same-shaped numpy arrays."""
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    v = maxc
    delta = maxc - minc
    safe_delta = np.where(delta > 1e-9, delta, 1.0)
    s = np.where(maxc > 1e-9, delta / np.where(maxc > 1e-9, maxc, 1.0), 0.0)
    is_r = (maxc == r) & (delta > 1e-9)
    is_g = (maxc == g) & (delta > 1e-9) & ~is_r
    is_b = (maxc == b) & (delta > 1e-9) & ~is_r & ~is_g
    h = np.zeros_like(maxc)
    h = np.where(is_r, np.mod((g - b) / safe_delta, 6.0), h)
    h = np.where(is_g, (b - r) / safe_delta + 2.0, h)
    h = np.where(is_b, (r - g) / safe_delta + 4.0, h)
    return h * 60.0, s, v


def _encode_fields(top, depth, ratio, valid, hue_range=HUE_RANGE):
    """The one place the physical -> pixel mapping is defined: a fixed affine (linear) encode of each quantity,
    shared by ``to_rgb()`` (encoding fresh bands from disk) and ``resample()`` (re-encoding after a resample) so
    the two can never drift apart. Returns (hue_deg, s, v), each in HSV's native ranges, ready for
    ``_hsv_to_rgb``. See the module docstring and ``decode_rgb()`` for why these are fixed constants rather than
    a per-scene percentile stretch."""
    v = np.zeros_like(top, dtype=np.float32)
    v[valid] = V_FLOOR + (1.0 - V_FLOOR) * np.clip(top[valid] / CAL_HEIGHT_MAX, 0.0, 1.0)
    frac = np.zeros_like(top, dtype=np.float32)
    safe = valid & (top > 1e-6)
    frac[safe] = np.clip(depth[safe] / top[safe], 0.0, 1.0)
    hue = hue_range[0] + frac * (hue_range[1] - hue_range[0])
    s = np.full_like(top, S_FLOOR, dtype=np.float32)
    if ratio is not None:
        s[valid] = S_FLOOR + (1.0 - S_FLOOR) * np.clip(ratio[valid] / CAL_RATIO_MAX, 0.0, 1.0)
    return hue, s, v


def _rgb_u8_from_fields(top, depth, ratio, valid, hue_range=HUE_RANGE):
    hue, s, v = _encode_fields(top, depth, ratio, valid, hue_range)
    r, g, b_ = _hsv_to_rgb(hue, s, v)
    rgb = np.stack([r, g, b_])
    rgb_u8 = np.zeros_like(rgb, dtype=np.uint8)
    rgb_u8[:, valid] = np.clip(rgb[:, valid] * 255.0, 0, 255).astype(np.uint8)
    return rgb_u8


def _cal_tags(hue_range=HUE_RANGE):
    return dict(cal_height_max=str(CAL_HEIGHT_MAX), cal_ratio_max=str(CAL_RATIO_MAX),
                cal_v_floor=str(V_FLOOR), cal_s_floor=str(S_FLOOR),
                cal_hue_lo=str(hue_range[0]), cal_hue_hi=str(hue_range[1]))


def to_rgb(cdm_tif, widthlength_tif=None, out_tif=None, hue_range=HUE_RANGE):
    """Turns the CDM's (canopy_top, canopy_depth, clear_base) bands -- plus, when given, the companion
    width:length ratio raster -- into one colourised depth-map-style composite, the way a colourised RGB-D
    camera depth map, a hypsometric/bathymetric tint map, or a medical colour-by-direction map encodes more
    than one physical quantity into a single picture a person can read at a glance:

      Value (brightness)  = canopy_top, FIXED-linear-mapped onto [V_FLOOR, 1] via CAL_HEIGHT_MAX -- the
                             ordinary "how tall is the canopy here" reading, exactly what a plain grey CHM
                             already shows, but with the same brightness meaning the same height in every plot.
      Hue (colour)         = canopy_depth / canopy_top -- the fraction of a tree's own height that is live
                             crown versus bare, clear stem below it. This is the whole point of this function:
                             two trees of the *same* canopy_top height but a different crown/clear-base split
                             (one whose crown reaches almost to the ground, one with a long clear bole and a
                             shallow crown up top) move together on brightness but land at opposite ends of
                             this hue -- exactly the distinction a flat per-band stretch cannot show, since all
                             three raw bands move together with height and would read as near-identical shades.
                             Already a physical ratio with a fixed [0, 1] domain, so it needs no scene-dependent
                             stretch at all.
      Saturation (vividness) = the tree's own crown width:length ratio, FIXED-linear-mapped via CAL_RATIO_MAX --
                             a short, broad crown reads as a vivid colour, a slender one as washed-out/greyish,
                             independent of both the height (value) and the depth/clearance split (hue).

    Unlike an adaptive per-scene percentile stretch, every one of these is a fixed, documented linear map, so
    the composite is quantitatively exact and decodable with ``decode_rgb()`` from the file alone -- see the
    module docstring. The calibration constants are also written into the file's own tags.

    Returns the path written, or raises if rasterio/the inputs are unusable (callers that treat this as a
    convenience view, not a required output, should wrap the call in their own try/except)."""
    import rasterio
    out_tif = out_tif or str(Path(cdm_tif).with_name(Path(cdm_tif).stem + "_rgb.tif"))
    with rasterio.open(cdm_tif) as src:
        top = src.read(1); depth = src.read(2); base = src.read(3)
        nodata = src.nodata
        profile = dict(src.profile)
    valid = (top != nodata) & (depth != nodata) & (base != nodata) & (top > 0)
    ratio = None
    if widthlength_tif:
        try:
            with rasterio.open(widthlength_tif) as rsrc:
                ratio = rsrc.read(1)
                rnodata = rsrc.nodata
            if rnodata is not None:
                valid = valid & (ratio != rnodata)
        except Exception:                                  # noqa: BLE001  missing/unreadable companion: fine,
            ratio = None                                     # saturation just falls back to a flat default below
    rgb_u8 = _rgb_u8_from_fields(top, depth, ratio, valid, hue_range)
    profile.update(dtype="uint8", count=3, nodata=0, compress="deflate")
    profile.pop("photometric", None)
    with rasterio.open(out_tif, "w", photometric="RGB", **profile) as dst:
        dst.write(rgb_u8)
        tags = dict(encoding="HSV depth-map composite, FIXED calibration (quantitatively exact -- see "
                              "decode_rgb()): value=canopy_top (height), "
                              "hue=canopy_depth/canopy_top (crown-vs-clear-bole fraction), "
                              "saturation=crown width:length ratio")
        tags.update(_cal_tags(hue_range))
        dst.update_tags(**tags)
    return out_tif


def ground_rgb(dem_tif, out_tif=None, base_color=(150, 118, 82), azimuth=315.0, altitude=45.0):
    """What ``to_rgb()``'s nodata gaps actually are underneath: bare ground, not a hole in the data. ``to_rgb()``
    keeps those gaps as true nodata on purpose, so every non-nodata pixel of that file stays exactly decodable
    (see its own docstring) -- a ground tint painted into the same raster would be a pixel ``decode_rgb()`` could
    not tell apart from a real, short canopy reading. This instead renders the run's own FAST_DEM (bare-earth
    ground elevation, already produced separately -- see the module docstring) as its own shaded, tan "bare
    ground" picture, meant to sit as a background layer *underneath* ``to_rgb()``'s own output in QGIS: load this
    one first (or lower in the layer order), ``to_rgb()``'s composite on top, and the canopy nodata gaps show
    real shaded terrain through them instead of grey/blank -- the whole tile reads as one continuous surface
    (ground where there is no tree, canopy where there is) without blurring what is and is not a decodable
    canopy pixel in the file that matters for that.

    A standard analytic hillshade (the same cos(zenith)*cos(slope) + sin(zenith)*sin(slope)*cos(azimuth-aspect)
    illumination model ``gdaldem hillshade`` uses, with its own default sun ``azimuth``/``altitude``) scales a
    single ``base_color`` from dark to light: flat, sun-facing ground reads as plain tan, a slope angled away
    from the sun reads as a darker shade of the same tan -- enough to show terrain relief without competing with
    the canopy composite's own, separate colour language. Has no nodata of its own: every valid DEM cell gets a
    colour, which is the point.

    Returns the path written, or raises if rasterio/the DEM is unusable."""
    import rasterio
    out_tif = out_tif or str(Path(dem_tif).with_name(Path(dem_tif).stem + "_ground_rgb.tif"))
    with rasterio.open(dem_tif) as src:
        z = src.read(1).astype(np.float64)
        nodata = src.nodata
        profile = dict(src.profile)
        px = abs(src.transform.a)
        py = abs(src.transform.e)
    valid = np.isfinite(z) if nodata is None else (z != nodata) & np.isfinite(z)
    zf = np.where(valid, z, np.nan)
    dzdy, dzdx = np.gradient(zf, py, px)
    dzdx = np.nan_to_num(dzdx); dzdy = np.nan_to_num(dzdy)
    slope = np.arctan(np.hypot(dzdx, dzdy))
    aspect = np.arctan2(dzdy, -dzdx)
    zen = np.radians(90.0 - altitude)
    az = np.radians(azimuth)
    shade = np.cos(zen) * np.cos(slope) + np.sin(zen) * np.sin(slope) * np.cos(az - aspect)
    shade = np.clip(shade, 0.15, 1.0)                        # floor so shaded slopes stay visibly "ground", not black
    base = np.array(base_color, dtype=np.float64) / 255.0
    rgb = base[:, None, None] * shade[None, :, :]
    rgb_u8 = np.zeros((3,) + z.shape, dtype=np.uint8)
    rgb_u8[:, valid] = np.clip(rgb[:, valid] * 255.0, 0, 255).astype(np.uint8)
    profile.update(dtype="uint8", count=3, nodata=None, compress="deflate")
    profile.pop("photometric", None)
    with rasterio.open(out_tif, "w", photometric="RGB", **profile) as dst:
        dst.write(rgb_u8)
        dst.update_tags(encoding="hillshaded bare-ground tint of FAST_DEM, for display only (no inverse decode "
                                  "-- load beneath to_rgb()'s canopy composite to fill its nodata gaps)")
    return out_tif


def decode_rgb(rgb_tif, hue_range=HUE_RANGE):
    """Exact inverse of ``to_rgb()``: recovers ``canopy_top``, ``canopy_depth``, ``clear_base`` and the crown
    width:length ratio straight from an RGB composite's own pixel values, using the calibration constants
    written into the file's tags (falling back to this module's current constants if a file predates them) --
    no companion files, point cloud, or original CDM bands needed. Lossy only to the uint8 quantisation already
    baked into the 3-byte-per-pixel file (worst case ~``CAL_HEIGHT_MAX / 255`` ~= 0.27 m per height step).

    Returns a dict with ``canopy_top``, ``canopy_depth``, ``clear_base``, ``width_length_ratio`` (each a 2-D
    float32 array), ``valid`` (bool array; nodata pixels are literal (0, 0, 0)) and ``profile`` (the rasterio
    profile, for the transform/CRS needed to turn cell counts into areas -- see ``plot_metrics_from_rgb()``)."""
    import rasterio
    with rasterio.open(rgb_tif) as src:
        rgb = src.read().astype(np.float32) / 255.0
        tags = src.tags()
        profile = dict(src.profile)
    r, g, b = rgb[0], rgb[1], rgb[2]
    valid = ~((r == 0) & (g == 0) & (b == 0))
    h_deg, s, v = _rgb_to_hsv(r, g, b)
    h_max = float(tags.get("cal_height_max", CAL_HEIGHT_MAX))
    r_max = float(tags.get("cal_ratio_max", CAL_RATIO_MAX))
    v_floor = float(tags.get("cal_v_floor", V_FLOOR))
    s_floor = float(tags.get("cal_s_floor", S_FLOOR))
    hue_lo = float(tags.get("cal_hue_lo", hue_range[0]))
    hue_hi = float(tags.get("cal_hue_hi", hue_range[1]))
    top = np.zeros_like(v, dtype=np.float32)
    top[valid] = np.clip((v[valid] - v_floor) / (1.0 - v_floor), 0.0, 1.0) * h_max
    frac = np.clip((h_deg - hue_lo) / max(hue_hi - hue_lo, 1e-9), 0.0, 1.0)
    depth = np.zeros_like(v, dtype=np.float32)
    depth[valid] = frac[valid] * top[valid]
    base = np.zeros_like(v, dtype=np.float32)
    base[valid] = np.maximum(top[valid] - depth[valid], 0.0)
    ratio = np.zeros_like(v, dtype=np.float32)
    ratio[valid] = np.clip((s[valid] - s_floor) / (1.0 - s_floor), 0.0, 1.0) * r_max
    return dict(canopy_top=top, canopy_depth=depth, clear_base=base, width_length_ratio=ratio,
                valid=valid, profile=profile)


def plot_metrics_from_rgb(rgb_tif, tree_id_tif=None, hue_range=HUE_RANGE):
    """Plot- or per-tree-level aggregate metrics computed DIRECTLY from a published RGB composite's pixel
    values (plus, optionally, its companion tree-id raster to split the aggregate by tree instead of pooling
    the whole footprint). This is the payoff of the fixed, invertible encoding above: these numbers need
    nothing but the RGB file itself to reproduce -- not the original point cloud, not the raw CDM bands.

    Canopy volume is the discretised form of the continuous crown-volume integral

        V = ∬_crown canopy_depth(x, y) dA

    i.e. the Riemann sum  V ~= sum_cells cell_area * canopy_depth(cell)  -- stacking each grid cell's own
    live-crown depth as a vertical column over that cell's footprint area and summing the columns. It needs no
    assumed geometric solid (ellipsoid, cone, ...), only the per-cell depth values already decoded above, so it
    is exact for whatever footprint shape the crown actually has, and handles two crowns whose canopies overlap
    in plan view the same way the raster itself does: each cell belongs to exactly one tree id (the tallest
    canopy at that cell, per ``build()``), so summing by tree id never double-counts a cell's area between trees.

    Returns ``{"plot": {...}, "per_tree": {tree_id: {...}}}`` (``per_tree`` only when ``tree_id_tif`` is given).
    Each metrics dict has ``n_cells``, ``area_m2``, ``height_mean``, ``height_max``, ``clear_base_mean``,
    ``clear_base_min``, ``canopy_depth_mean``, ``canopy_volume_m3`` and ``width_length_ratio_mean``."""
    info = decode_rgb(rgb_tif, hue_range=hue_range)
    top, depth, base, ratio, valid = (info["canopy_top"], info["canopy_depth"], info["clear_base"],
                                       info["width_length_ratio"], info["valid"])
    tr = info["profile"]["transform"]
    cell_area = abs(tr.a * tr.e)

    def _agg(mask):
        n = int(mask.sum())
        if n == 0:
            return None
        return dict(n_cells=n, area_m2=n * cell_area,
                    height_mean=float(top[mask].mean()), height_max=float(top[mask].max()),
                    clear_base_mean=float(base[mask].mean()), clear_base_min=float(base[mask].min()),
                    canopy_depth_mean=float(depth[mask].mean()),
                    canopy_volume_m3=float((depth[mask] * cell_area).sum()),
                    width_length_ratio_mean=float(ratio[mask].mean()))

    result = {"plot": _agg(valid)}
    if tree_id_tif:
        import rasterio
        with rasterio.open(tree_id_tif) as tsrc:
            ids = tsrc.read(1)
        per_tree = {}
        for k in np.unique(ids[ids > 0]):
            agg = _agg(valid & (ids == k))
            if agg:
                per_tree[int(k)] = agg
        result["per_tree"] = per_tree
    return result


def resample(rgb_tif, out_tif, scale, hue_range=HUE_RANGE):
    """Change the RGB composite's cell size by ``scale`` (0.5 = half the resolution / double the cell size;
    2.0 = double the resolution) the mathematically correct way: DECODE to physical units first, resample
    THOSE, then re-encode -- never resample the RGB bytes themselves. The reason: ``_encode_fields()``'s
    HSV construction is a non-linear, piecewise map (6 hue sectors), so bilinearly blending two RGB pixels does
    NOT equal the RGB encoding of the blend of their underlying physical values -- interpolate-then-encode and
    decode-then-interpolate do not commute for a non-linear map, only for a linear one. Decoding first sidesteps
    that entirely, since each physical field (canopy_top, canopy_depth, clear_base, ratio) is stored as a plain
    fixed affine (linear) encoding, for which resampling and decoding DO commute exactly, up to the uint8
    quantisation already present in the source file.

    Downsampling (``scale < 1``, coarser cells) applies a nodata-aware Gaussian low-pass pre-filter, sized to
    the new cell size, before decimating -- what the Nyquist-Shannon sampling theorem requires: a signal must be
    band-limited below the new, coarser Nyquist frequency before it is resampled, or spatial detail finer than
    the new cell can't be represented and folds back as spurious low-frequency texture (aliasing) instead of
    simply disappearing. Upsampling (``scale > 1``) needs no such filter -- no new high-frequency content is
    being invented, only interpolated -- and uses linear interpolation: a higher-order spline can overshoot past
    the true local max/min right at a crown's edge (where a field drops abruptly to the next tree or to nodata),
    which would quietly inflate a decoded height or depth beyond anything actually observed; linear interpolation
    cannot produce a value outside the range of its neighbours, which matters more here than extra smoothness.

    Re-encodes with the SAME fixed calibration as ``to_rgb()``, so a pixel at the new resolution still means
    exactly the same physical thing as one at the old resolution; verify with ``decode_rgb()`` on the output."""
    import rasterio
    from rasterio.transform import Affine
    from scipy.ndimage import gaussian_filter, zoom
    info = decode_rgb(rgb_tif, hue_range=hue_range)
    valid = info["valid"]
    profile = dict(info["profile"])
    fields = {k: info[k] for k in ("canopy_top", "canopy_depth", "clear_base", "width_length_ratio")}
    mask = valid.astype(np.float32)
    if scale < 1.0:
        sigma = 0.5 / scale          # ~half the new, coarser cell size, in old-cell units: a standard
        wsum = gaussian_filter(mask, sigma)      # anti-alias choice for the Nyquist pre-filter above
        wsafe = np.where(wsum > 1e-6, wsum, 1.0)
        out_fields = {}
        for name, arr in fields.items():         # normalised convolution: nodata cells contribute zero weight
            num = gaussian_filter(arr * mask, sigma)                # rather than silently pulling the mean down
            out_fields[name] = np.where(wsum > 1e-6, num / wsafe, 0.0)
        mask_f = (wsum > 0.25).astype(np.float32)
        order = 1
    else:
        out_fields = fields
        mask_f = mask
        order = 1                    # linear: cannot overshoot past neighbouring values (see docstring)
    top = np.clip(zoom(out_fields["canopy_top"], scale, order=order), 0, None)
    depth = np.clip(zoom(out_fields["canopy_depth"], scale, order=order), 0, None)
    ratio = np.clip(zoom(out_fields["width_length_ratio"], scale, order=order), 0, None)
    valid2 = zoom(mask_f, scale, order=1) > 0.5
    old_tr = profile["transform"]
    new_tr = Affine(old_tr.a / scale, old_tr.b, old_tr.c, old_tr.d, old_tr.e / scale, old_tr.f)
    rgb_u8 = _rgb_u8_from_fields(top, depth, ratio, valid2, hue_range)
    profile.update(height=rgb_u8.shape[1], width=rgb_u8.shape[2], transform=new_tr, dtype="uint8", count=3,
                    nodata=0, compress="deflate")
    profile.pop("photometric", None)
    with rasterio.open(out_tif, "w", photometric="RGB", **profile) as dst:
        dst.write(rgb_u8)
        tags = dict(encoding="HSV depth-map composite, FIXED calibration (quantitatively exact -- see "
                              "decode_rgb()): value=canopy_top (height), "
                              "hue=canopy_depth/canopy_top (crown-vs-clear-bole fraction), "
                              "saturation=crown width:length ratio",
                    resampled_from=str(rgb_tif), resample_scale=str(scale))
        tags.update(_cal_tags(hue_range))
        dst.update_tags(**tags)
    return str(out_tif)
