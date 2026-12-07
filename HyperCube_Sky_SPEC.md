# Sky Layers — an Aladin-style sky panel for HyperCube

## Context

The cube viewport can currently show **one** background image chosen from three
hard-coded HiPS (HST I, HST B, Chandra RGB), in `HyperCube.py`
`_show_bkg_image_dialog` (~L3376) → `_load_hips_background` (~L3645) →
`_draw_bkg_overlay` (~L3795). Limits found while reading it:

- One layer only; the cube's own opacity is the only blend control.
- The image is resampled **onto the cube's pixel grid** (3× FOV padding), so HST
  (0.05″) is blurred to cube pixels (0.3–0.7″).
- RGB surveys are collapsed to grey.
- Rotate/flip (`_cube_redraw_transformed`, ~L3285) transform only the cube image;
  the background is drawn untransformed.
- "The cube image" is found by elimination ("every image that isn't
  `_bkg_artist`"): in the brightness/contrast drag (~L2863, ~L2895), the field
  extent (~L2917), the viewport restore (~L7855) and the opacity slider (~L3874).
  That breaks as soon as there are several layers.

Goal: what Aladin offers, inside HyperCube.
- **(A)** Browse imaging across the EM spectrum: all-sky HiPS surveys, plus
  archival pointed images from MAST, ESO, IRSA and HEASARC.
- **(B)** Catalog sources inside the cube's field of view.
- **(C)** Any number of layers, each with its own opacity.

Your choices: all four archives; a floating modeless window; layers fetched at
the survey's native resolution (capped); pixel data embedded in sessions.

**Measured feasibility** (live query, Mrk 273): the CDS **MocServer** returns
**453 image HiPS** covering the position (119 IR, 99 radio, 83 optical, 27 X-ray,
21 γ, 14 UV, …, with Aladin's own category tree, e.g. `Image/Optical/DSS`). The
list includes DSS2 colour, Pan-STARRS, AllWISE and 10+ HST filter mosaics. It
also returns **730 catalog tables** whose coverage overlaps, including archive
logs (HST, Chandra, CFHT, Gemini). This is the same discovery service Aladin
uses, so (A1) and (B) come from one documented API.

## Approach

### New module `HyperCube_Sky.py` (Qt-free, like `HyperCube_SelfSky.py`)
Holds everything except drawing and widgets, so it is unit-testable and the GUI
stays thin.

- **Geometry.**
  - `CubeSky.from_header(header, shape)`: the 2-D celestial WCS, lifted out of
    `_load_hips_background` (~L3649–3690).
  - `footprint()` and `world_to_cube_px()`.
  - `layer_grid(native_scale, field_factor=3, max_px=3000)` → `(wcs, shape,
    extent_in_cube_px)`. The oversampling factor is clamp(cube pixel / native
    pixel, 1, 8), capped so a layer never exceeds ~9 Mpx.
- **Layer model.** Dataclasses `ImageLayer` and `CatalogLayer`.
  - Shared fields: id, name, source recipe, visible, opacity, order.
  - Images: data (float32, or uint8 RGB), extent, cmap/scale/stretch/
    brightness/contrast.
  - Catalogs: a pandas table, ra/dec columns, marker/colour/size.
  - `to_session()` / `from_session()`, plus migration of the old session
    `background` dict into a single `ImageLayer`.
- **Discovery** (`discover_hips`, `discover_catalogs`): MocServer `query` with
  RA/Dec/SR of the footprint, `intersect=overlaps`, `fmt=json`. Fields: ID,
  obs_title, obs_regime, em_min/em_max, hips_order, hips_tile_format,
  client_category, moc_sky_fraction. Results are cached per target in memory and
  on disk.
- **HiPS fetch** `fetch_hips(hips_id, grid)`:
  - Uses `astroquery.hips2fits.query_with_wcs`, as today.
  - Asks for FITS when `hips_tile_format` contains fits; otherwise asks for
    jpg/png and **keeps RGB**.
  - The native scale comes from `hips_order`.
- **Archival search** `search_archives(footprint, archives)` with pyvo:
  - Each archive is queried through its ObsCore TAP or SIA2 endpoint, filtered
    to `dataproduct_type='image'`, `calib_level≥2`, overlapping the footprint.
  - Each archive is its own small adapter class (MAST, ESO, IRSA, HEASARC).
    Stage 0 probes which protocol each one actually serves.
  - Results are normalised into one table: archive, collection, instrument,
    filter, band, exposure time, date, pixel scale, estimated size, access URL.
- **Archival fetch** `fetch_fits_image(url)`:
  - Streamed download into the cache, with a size warning (default threshold
    200 MB).
  - Finds the HDU with a celestial WCS. For 3-D data (e.g. a MUSE cube), takes
    the median over the spectral axis to make a white-light image.
  - **Reprojects without new dependencies**: astropy WCS world↔pixel plus
    `scipy.ndimage.map_coordinates` (bilinear). The same path serves
    **"+ Local FITS…"**.
- **Catalogs** `query_catalog(source, footprint, margin)`:
  - Presets: SIMBAD (`astroquery.simbad`), NED (`astroquery.ipac.ned`), and
    VizieR tables (`astroquery.vizier`) for Gaia DR3, 2MASS, AllWISE, SDSS,
    PS1, GALEX, CSC 2.1, 4XMM, FIRST and NVSS.
  - Any other table from the MocServer catalog list can be queried by its
    VizieR ID.
  - Returns a DataFrame plus cube-pixel x/y, and keeps only rows inside the
    footprint polygon (plus margin).
- **Disk cache**: `~/.hypercube/sky_cache/`, keyed by a hash of service, ID and
  grid WCS. Re-adding a layer, or reopening a target, is then instant.

### GUI (`HyperCube.py`)
- **One cube-artist reference.** `draw_image` stores `self._cube_artist`. The
  five "not `_bkg_artist`" sites use it instead.
- **Renderer.** `_render_sky_layers()` replaces `_draw_bkg_overlay`.
  - Image layers: one `imshow` per visible layer in stack order (zorder), with
    `alpha=opacity`, at its own extent.
  - Catalog layers: one `scatter` per layer.
  - The cube is a row in the stack, so its opacity works like any other layer's.
    `cube_opacity_slider` stays as a shortcut bound to that row.
  - The current rotate/flip transform is applied to layer data and extents and
    to catalog x/y (fixes the existing bug). It is called from `draw_image`
    where `_draw_bkg_overlay` is called today (~L7929).
  - `_cube_field_extent` takes the union of the layer extents.
- **Sky Layers window**: floating, modeless, `Qt.Tool | WindowStaysOnTopHint`,
  reference held on `self._sky_dlg` (same pattern as the Self-Sky and Mask
  Spaxels dialogs). Contents:
  - The stack: one row per layer with a visibility checkbox, name, opacity
    slider and %, reorder by drag, and remove.
  - Properties of the selected row: today's cmap/scale/stretch/brightness/
    contrast controls for images; colour/marker/size/label column for catalogs.
  - The existing global **Align X/Y + Update cube WCS + Revert + Export
    alignment**. These apply to all sky layers and catalogs; `_lock_in_wcs`
    folds the nudge into every layer's extent.
  - Add buttons: **+ Survey…**, **+ Archival image…**, **+ Catalog…**,
    **+ Local FITS…**, plus quick presets (HST I/B, Chandra, DSS2 colour,
    Pan-STARRS, AllWISE).
- **Survey browser**: a tree of regime → Aladin `client_category`, with a
  filter box. A details pane shows title, wavelength range, native pixel scale
  and sky coverage. Double-click adds the layer.
- **Archive browser**: a sortable results table (archive, instrument, filter,
  exposure, date, size). Add downloads, reprojects and inserts the layer.
- **Catalog browser**: presets plus a searchable MocServer list.
  - Added catalogs appear as markers.
  - **Hover** shows a tooltip (name, type, magnitude, z when present); **click**
    shows the full row.
  - A table view per catalog: selecting a row highlights its marker.
    Export to CSV.
- **Threading**: every network call runs in a `QThread` worker, with a status
  line and Cancel, so the GUI never blocks (today's fetch freezes the window).
- **Sessions**: a new `sky_layers` key holds image data (float32/uint8) and
  catalog tables. Old sessions' `background` key migrates to one layer.
  `bkg_image_btn` and the Cube-menu action open the new window.

### Stages (spec-first, stop at each checkpoint, per the CLAUDE.md convention)

0. **Spec + probes.**
   - Save this plan as `HyperCube_Sky_SPEC.md` and add a CLAUDE.md pointer.
   - Probe script: MocServer, hips2fits, VizieR, SIMBAD, NED, and the
     MAST / ESO / IRSA / HEASARC TAP and SIA endpoints. Record which protocol
     and columns each archive really serves, and response times.
   - *Checkpoint:* probe report.
1. **Layer model + renderer.**
   - `HyperCube_Sky` geometry and layers; `_cube_artist` refactor; renderer
     with rotate/flip.
   - The current three buttons become presets that create layers. Session
     migration.
   - *Checkpoint:* an old session draws as before (screenshot); two layers with
     independent opacity; rotate/flip keeps registration.
2. **Survey browser (A1)**: MocServer tree, native-resolution fetch, RGB,
   threads, cache.
   - *Checkpoint:* HST F814W layer at Mrk 273 is visibly sharper than today's;
     DSS2 colour renders in colour.
3. **Archives (A2)**: four adapters, results table, download, reproject;
   Local FITS.
   - *Checkpoint:* one image from each archive registers on a known cube to
     ≲1 cube pixel; a MUSE cube collapses to white light.
4. **Catalogs (B)**: presets, MocServer list, markers, hover/click, table, CSV.
   - *Checkpoint:* SIMBAD + Gaia DR3 at Mrk 273; marker positions agree with
     catalog RA/Dec through the cube WCS to <0.1 px.
5. **Window polish**: drag reorder, global alignment across layers, sessions
   round-trip, README section, `pyvo` added explicitly to `hypercube.yml`
   (currently present only as an astroquery dependency).

### Critical files
- `HyperCube_Sky.py` (new); `test_sky.py` (new); `HyperCube_Sky_SPEC.md` (new).
- `HyperCube.py`: background dialog/fetch/draw (~L3374–3900), `draw_image`
  (~L7800–7950), the five `_bkg_artist`-exclusion sites, session save/load
  (~L4928, ~L5210), `_lock_in_wcs` / `_export_alignment` (~L3913–4060).
- `hypercube.yml`, `README.md`, `CLAUDE.md`.

## Verification
- `test_sky.py` (offline):
  - WCS/footprint/grid round-trip.
  - Reprojection against a synthetic WCS: shift, rotation, scale. A point
    source must land within 0.05 px.
  - Oversampling and cap.
  - MocServer JSON parsing from a saved fixture.
  - Catalog → cube-pixel mapping including alignment and rotate/flip.
  - Session round-trip and migration of the old `background` key.
  - Network tests marked and skipped offline.
- Headless GUI scripts (offscreen Qt, as used for the hover and layout work) on
  the Mrk 273 and UGC 5101 sessions:
  - add layers, toggle, reorder;
  - screenshots;
  - confirm no clipping and correct registration after rotate/flip;
  - time the hover with 3 image layers + 1 catalog (target: <10 ms over today).
- The full existing test suite still passes; `HyperCube.py` keeps CRLF.
- Each stage ends with you trying it in the GUI before the next begins.

## Risks / notes
- Service availability and latency vary; every fetch is cancellable and cached,
  and failures are reported per archive rather than failing the whole search.
- Pointed archival images can be hundreds of MB (HST drizzled, Chandra event
  files). Prefer archives' cutout services where the Stage 0 probe finds them,
  and warn before large downloads.
- Embedded sessions grow by ~5–30 MB per image layer at native resolution;
  stored as float32/uint8.

## Stage 0 findings (2026-12-02, `sky_probe.py` + follow-ups, target Mrk 273 unless noted)

**Context: CDS is in an incident.** VizieR's and SIMBAD's landing pages are CDS
fallback pages (updated 2026-11-09): a cybersecurity incident in Strasbourg has
taken systems offline, so "access to SIMBAD, VizieR, Aladin image surveys,
X-Match … on cds.unistra.fr is currently degraded". The pages load in a browser;
the **query endpoints behind them return 404**. Re-probe when CDS recovers.

| Service | Status | Time | Result / note |
|---|---|---|---|
| MocServer (alasky) images | ok | 6.5 s | 453 HiPS; em_min on 340, client_category on 369 |
| MocServer catalogs | ok | 1.2 s | 730 tables (metadata sparse: client_category on 18) |
| hips2fits HST I, FITS | ok | 1.9 s | 200² float32 at 0.05″/px — native-resolution fetch works |
| hips2fits DSS2 colour / Chandra | ok | 0.3 s | 200²×3 uint8 — RGB preserved |
| VizieR (CDS, astroquery) | **404** | — | incident; all four listed mirrors time out from here (NAOJ / China-VO are http-only) |
| SIMBAD (CDS) | **404** | — | incident |
| SIMBAD TAP, **simbad.harvard.edu** | ok | 0.3 s | 15 objects (Mrk 273N/NE …). astroquery's `Simbad.server` is ignored by its TAP path → query the mirror with **pyvo** directly |
| NED (astroquery) | ok | 8.2 s | 31 objects with type, velocity, z |
| IRSA TAP catalogs | ok | 8–11 s | AllWISE `allwise_p3as_psd`, 2MASS `fp_psc` |
| ESA Gaia TAP (gea.esac.esa.int) | timeout | 75 s | the CDS page's recommended Gaia route; re-probe |
| Chandra CSC 2.1 TAP | ADQL error | — | server lacks `CIRCLE`; needs its own cone syntax |
| MAST CAOM ObsCore TAP | 504 | 65 s | unusable; **astroquery.mast `Observations.query_region` works**: 167 image obs (HST 89, HLA 34, JWST 18, PS1 10, TESS 6, SDSS 4) in 14 s |
| ESO ObsCore TAP (https) | ok | 19–22 s | 0 at Mrk 273 (Dec +56, below Paranal's sky); **73 at IRAS 07251-0248**: ALMA cube 44, VIRCAM image 24, MUSE cube 5; size median 77 MB, max 3 GB; `access_estsize` can be masked |
| IRSA ObsCore TAP | ok | 15 s | 28 images (NEOWISE, WISE, SPHEREx); access via **DataLink** |
| IRSA SIA2 | ok | 1.1 s | 500 rows (SPHEREx, Spitzer SHA) — faster than its TAP |
| HEASARC ObsCore TAP | ok | 3.7 s | 110 images (XMM RGS/EPIC, Chandra ACIS-S, Swift/UVOT, NuSTAR); DataLink access; no `s_pixel_scale` |

**Consequences for the plan**
1. **Catalogs (Stage 4) must not depend on VizieR alone.** Each preset gets an
   ordered list of providers, tried in turn and reported per provider:
   - SIMBAD: CDS → Harvard mirror (pyvo TAP).
   - Gaia DR3: VizieR → ESA archive TAP.
   - AllWISE / 2MASS: IRSA TAP → VizieR.
   - NED: astroquery.
   - CSC 2.1: CXC TAP with its own cone syntax.
   - Generic MocServer tables: VizieR with a configurable mirror.
2. **Archives (Stage 3) adapters:**
   - MAST via `astroquery.mast` (not TAP).
   - ESO via ObsCore TAP with masked-size handling; **ALMA filtered out by
     default** (radio cubes); MUSE via its DataLink white-light image rather
     than the 3 GB cube where available.
   - IRSA via SIA2 for search, DataLink for access.
   - HEASARC via ObsCore TAP + DataLink.
   - Generic DataLink resolution is shared by IRSA, HEASARC and ESO.
3. **Surveys (Stage 2) are unaffected:** MocServer and hips2fits on alasky work
   now, including native 0.05″ and RGB.
4. Searches take 1–22 s, so threading (planned) is required.

## Stage 1 outcome (2026-12-02)

Built: `HyperCube_Sky.py` (layer model, `LayerStack`, `field_grid`, `fetch_hips`,
`normalize`/`stretch_limits`, `view_image`/`view_points`), the Sky Layers window
(rows: visible / name / opacity / ▲▼ / ✕; selected-layer display settings; shared
registration + WCS lock/revert/export), `_render_sky_layers`, and the
`_cube_artist` refactor. `test_sky.py`: 45 offline tests.

Checkpoint (headless, real GUI):
- **Old sessions draw identically.** Mrk 273 (HST B) and UGC 5101 (HST I):
  background and cube pixels, extents, alphas, colormaps, stacking and zoom all
  equal between the committed GUI and the new one.
- Two layers with independent opacity / visibility / colormap; reorder above and
  below the cube; remove; remove-all restores cube opacity.
- **Registration under all 16 rotate/flip combinations** (it was broken before:
  the background was drawn unrotated).
- New-format session round trip.
- Chandra is now kept in colour (it was converted to grey).

Decisions / findings:
- **Presets use HiPS IDs** (`CDS/P/HST/I`, `CDS/P/HST/B`): the old
  `alaskybis.cds.unistra.fr` URLs time out while CDS is degraded; the ID gives the
  same survey (r = 0.9998 on the same grid) in 2 s.
- The cube's stack position, alpha and visibility are applied by the renderer;
  sky-layer zorders live in [0, 0.9] so the spaxel box, contours and labels stay
  on top.
- A new cube clears the stack (layers are positioned in the old cube's grid).
- Brightness/contrast drag acts on the cube artist only (it also used to change
  the S/N contour's clim).
- Hover with 3 layers: 35 ms vs 24 ms with none (+11 ms; the target was +10). Each
  hover redraws the cube canvas including every layer; blitting the spaxel box
  (planned for Stage 5) removes it.

## Stage 2 outcome (2026-12-02)

Built:
- `discover_surveys` / `survey_record` (MocServer, disk-cached 7 days),
  `Survey`, `group_surveys` (Aladin's tree), `em_label`, `native_oversample`,
  cached `fetch_hips`, `make_survey_layer`.
- GUI: `_BackgroundTask` (QThread) + `_sky_run`; async `_add_hips_layer`; survey
  browser (regime → collection tree, filter, details, multi-add, native/cube
  choice); Resolution setting and 6 presets (+ DSS2 / Pan-STARRS / AllWISE
  colour) in the Sky Layers window.
- **Hover blitting**: the spaxel box and readout are animated artists; a hover
  restores the saved background and draws only those.

Checkpoint (headless, Mrk 273 session):
- **HST-I (F814W et al.) native: 2998×1182 px at 5.71× the cube resolution
  (0.050″)**, 5.4× the high-frequency (Laplacian) power of the cube-grid layer;
  same field and registration (r = 0.979 after downsampling). 15–16 s cold,
  0.3 s from the disk cache.
- DSS2 colour arrives as RGB uint8.
- Browser: 453 surveys in 1.5 s, grouped Gamma-ray … Radio, Density maps,
  Outreach (7 left in "Other"); text filter; double-click adds GALEX NUV.
- The GUI thread never blocks on a fetch.
- Hover with 5 layers / 7.4 Mpx: **187 ms → 14–19 ms**; blitted frame
  pixel-identical to a full redraw. Legacy single layer: 27 → 16 ms.

Findings / decisions:
- Aladin's top-level categories also include `Ancillary/…` (SIMBAD
  bibliography, Gaia, VizieR densities) and `Outreach/…`; filed as "Density
  maps" and "Outreach", not imaging.
- Native resolution never goes coarser than the cube (DSS2 at ~1″ on a 0.29″
  cube stays on the cube grid).
- The 3000 px/side cap bounds a native layer's size (k = 5.71, not 5.8, for
  HST on Mrk 273).
- The animated hover artists are left out of `savefig`. No current export saves
  the cube figure; keep that in mind if one is added.

### Stage 2 follow-ups (user feedback, 2026-12-02)
- **New layers go on TOP of the stack** (above the cube, as in Aladin);
  migrating an old session still puts its background under the cube.
- **Brightness/contrast drag targets the selected layer** while the Sky Layers
  window is open (left-drag; right-click is the cube's context menu). It reverts
  to the cube when the window closes or the Cube row is selected. Single-band
  layers change via colour limits (`bc_clim`, proven equal to re-normalising),
  colour layers via a cheap clip (`apply_bc`), so megapixel layers drag live.
  The window's sliders use the same fast path.
- Survey browser:
  - orange ▸/▾ branch arrows (drawn once into `sky_cache/ui/`);
  - a flat list sortable by name / regime / band (wavelength) / pixel scale.
    Clicking a header in the grouped view jumps there; untick "Flat list" to
    return. Unknown band/pixel sort last either way.
  - Expand/Collapse all.
  - Add feedback: progress bar n/m; ⏳ → ✓ / ✗ on each entry; "Finished —
    added k of n" line; surveys already in the stack shown ✓.

## Stage 3 outcome (2026-12-03)

Built: `HyperCube_SkyArchives.py` (Qt-free: five archive searches, partial / cutout /
whole-file fetches, `reproject`, `local_fits_layer`), `test_sky_archives.py` (17 offline
tests), and in the GUI the archive browser, **Local FITS…**, and `_sky_add_async`, the one
fetch-and-add path shared by surveys, archives and local files.

| Archive | Search | Fetch |
|---|---|---|
| MAST HST/JWST | `astroquery.mast`, level ≥3, public | byte range: only the rows over the field (ACS `_drc` = 392 MB whole); ~40–50 s cold, 2 s cached |
| MAST HLA, PS1 | same | fitscut cutouts |
| ESO | ObsCore TAP, no ALMA | images: `dataportal` file by dp_id; IFU cubes: white-light auxiliary (0.5 MB, not 3 GB) via data link |
| IRSA | SIA2, calib 3–4, science | direct |
| Chandra | CXC SIA | direct |
| HEASARC (Swift, XMM EPIC) | ObsCore TAP, retried (500/503 in spells) | data link |

Excluded because they cannot be layers: HEASARC PNG previews, NuSTAR links (resolve to
nothing), XMM/RGS (dispersed spectra), MAST catalogs and TESS frames.

Verified: synthetic stars land within 0.05 cube px at every scale / rotation tested; a
partial read equals the whole file; a cube added as a local FITS lands on itself (r = 0.9997).

**HST astrometry at Mrk 273 is off by 1.3″.** Against Pan-STARRS DR2 catalog positions (tied
to Gaia), the HST-I HiPS and the archive ACS F814W image both sit at dRA +1.17″, dDec −0.53″
(scatter 0.03–0.05″, 7–8 sources) while Pan-STARRS images, fetched two ways, are within
0.25″. It is the data, not the resampling. Consequences: a cube registered to HST here inherits
the error, and the single shared registration nudge cannot align HST and Gaia-tied layers at
once (a per-layer nudge would). Only Mrk 273 has been measured.

## Stage 4 outcome (2026-12-03)

`HyperCube_SkyCatalogs.py` (Qt-free) + `test_sky_catalogs.py`. Sky Layers → "Catalog sources in this
field…": 12 common catalogs (★) and every current VizieR table covering the field (676 at Mrk 273).

- **Providers in order, per catalog.** The VizieR mirror at Harvard is first; the CDS front end still
  answers with a fallback page. SIMBAD uses its Harvard mirror. "Nothing here" (`NoSources`, names the
  service) and "no service answered" are separate outcomes. The mirror returns an empty table for at
  least one old catalog (IV/38), so "0" means "according to that service".
- **Catalogs always draw above images** (`LayerStack._catalogs_on_top`); a later image cannot hide them.
- Gaia positions are epoch 2016 from every provider. Other VizieR tables use VizieR's `_RAJ2000/_DEJ2000`.
- Hover = tooltip; click (not drag) = full row in the table, ringed on the cube (blitted). ~1 ms per hover.
- **Two registrations, two meanings.** `LayerStack.dx/dy`: the CUBE's coordinates are off; only this is
  written to the WCS or exported. `layer.dx/dy`: that IMAGE's coordinates are off (HST at Mrk 273).
- **Download fix (Stage 3).** A network error on a partly-read image used to start a whole-file download
  silently. Now only `NotPartial` (no byte ranges / compressed) does, and never above `BIG_DOWNLOAD_MB`.

**Post-Stage-4 fix.** VizieR declares some text columns (`SimbadName` in ~70 tables, `Ref`…) as variable-length
number lists; "Mrk 273" became `[--, 273.0]` and opening the row crashed. `_text_columns` reads them as text.

## Stage 5 outcome (2026-12-03) — the spec is built

Drag ⠿ to reorder (`_DragGrip`, `LayerStack.move_to`), README section, `pyvo` in `hypercube.yml`, session file
round trip verified with images + catalogs + both kinds of shift. Also `install_error_handler`: an uncaught error
in a Qt slot no longer aborts HyperCube (shown once per distinct error, with Save Session).
Open: the disk cache has no size limit; no absolute astrometry check of HLA/JWST/Chandra/ESO/IRSA layers.
