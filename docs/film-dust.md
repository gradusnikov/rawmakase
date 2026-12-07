# Monochrome film dust detection (experimental)

RAWmakase's Infrared Dust Removal ([retouching](retouching.md#infrared-dust-removal))
needs a physical infrared plane, which traditional silver black-and-white film
doesn't give: its silver blocks infrared like dust does. This work detects dust and
hairs from the **visible samples alone** with a small network, and repairs them with
the same healing Infrared Dust Removal uses. Colour scans with infrared are the source
of supervision and a proxy validation domain; the goal is monochrome film.

Status: the native contract, inference, repair adapter and the offline data,
labelling, synthesis, training, export and evaluation tools exist. Nothing is in the
app yet. Traditional silver B&W effectiveness stays **unverified** until the
validation and test regions of the B&W rolls are annotated and scored.

How to run everything, annotate and read the outputs: the
[user guide](../tools/film-dust/README.md). This page is the design: the contract,
the data, the rules each stage follows and what has been measured.

## Data at hand

| Collection | Frames | Groups | Use |
|---|---|---|---|
| Kodak Gold 200, SilverFast HDRi TIFF with infrared | 110 (one folder) | 1 | IR supervision (training only); no independent colour proxy evaluation |
| Ilford HP5 Plus (traditional silver B&W), SilverFast 16-bit LinearRaw DNG, no infrared | 351 | 10 rolls (one folder each) | 6 rolls training (grain calibration), 2 validation, 2 test: real target-domain evaluation once annotated |
| Canon digital colour photographs (CR2) | 566 developed | 15 shoots | clean scene sources for synthesis, each shoot in one partition (training 9 shoots and 420 photographs, validation 3 and 97, test 3 and 49). `Pictures\Hasselblad` is **not** a source: it holds camera scans of negatives, which were first used by mistake and removed |
| Negatives digitized with a camera (CR2: the `Hasselblad` folders and `2025-09-02 Plan Filmowy`) | 246 | 12 rolls | their own film kind `camera-bw`, read through the experimental `--camera` path: 7 rolls training, 3 validation, 2 test |

### Camera-digitized negatives (experimental)

`predict`, `heal` and `canonical` take `--camera` for a camera RAW of a negative: it is
developed at full size (camera RGB, white balance divided out) and scaled by one gain
for the whole frame so that its 99.5th percentile of intensity lands at
`--camera-level` (0.85), then read as 16-bit samples. This is outside contract
version 1, which is a film scanner's own samples, and provenance says so
(`within_contract: false`, `camera_gain`). Such negatives are sampled at about
50 px/mm against the scanner's 142, so synthesis takes `--defect-scale` to draw defects
at that size, and their grain is calibrated on their own training folders.

## Where things are

| Part | Where | Runs |
|---|---|---|
| Pack contract, scanner intensity, tiler, ONNX session | [`crates/rawmakase-dust`](../crates/rawmakase-dust/src/lib.rs) | native |
| Scanner samples and infrared page | [`rawmakase_decode::raster::scanner`](../crates/rawmakase-decode/src/raster/scanner.rs) | native |
| IR analysis before morphology, healing by explicit mask and film region | [`infrared::offline`](../crates/rawmakase-engine/src/develop/retouch/infrared/offline.rs) | native |
| Grain as a generator | [`effects::add_grain_encoded`](../crates/rawmakase-engine/src/develop/effects.rs) | native |
| `film-dust` program | [`tools/film-dust`](../tools/film-dust/src/main.rs) | native, no Python |
| Offline tools | [`tools/film-dust/python/film_dust`](../tools/film-dust/python/film_dust/__init__.py) | Python, development only |

Inference and repair never run Python: `film-dust predict` and `film-dust heal` are
Rust over the ONNX Runtime the app already loads (`rawmakase-inference`). Python
prepares data, trains, exports and scores saved native outputs; it never decodes a
scan for training tensors (it reads the native `canonical` output) and never tiles a
frame for deployment (its tiler mirror exists for parity checks only).

## Input contract, version 1

Frozen from the Plustek OpticFilm 8300i / SilverFast 9.2.9 HDRi scans
(`scanner-intensity-transmission` version 1, `film-dust-native 1`):

- **File.** A TIFF whose first page is 16-bit integer RGB or grayscale, no ICC
  profile, or a SilverFast DNG whose raw SubIFD is uncompressed 16-bit `LinearRaw`
  (one or three samples) with nothing that rescales or crops it (no black or white
  level, linearization table, active area or default crop); either with `Software`
  SilverFast and an XMP that declares linear samples
  (`HDRScan="Yes"`, `Gamma="1"`, `GammaMakernotes` 1 when given) and a negative
  (`Negative="Yes"`). Anything else is refused with the reason; nothing is read as
  linear by assumption. The infrared page is SilverFast's HDRi page
  (`NewSubfileType` 4, 16-bit BlackIsZero, the colour page's size), chosen by its
  tags, never by index; the reduced preview (`NewSubfileType` 1) is skipped.
- **Samples.** The scanner's linear code values, turned upright by the file's
  orientation, full resolution, before any crop, lens correction, inversion or edit.
  Polarity is the negative's transmission as scanned (dust is darker).
- **Model input.** Scanner intensity: `(r + g + b) / (3 × 65535)` for RGB, `v / 65535`
  for grayscale, in `f32`. A scanner measure, not a calibrated luminance. No per-tile
  or per-frame levels. The infrared plane is never an input.
- **Network.** `[N, 1, H, W]` float in, `[N, 1, H, W]` confidence (sigmoid) out, named in
  the pack's `dust-model.json`. The network's own first step is a fixed log of the
  transmission, inside the ONNX graph.
- **Tiling.** Square tiles (512 by default) every `tile − overlap` pixels, a last
  tile ending on the edge, mirrored past the frame's edge pixels, blended by ramps
  over the shared overlap (64 by default). No resizing. Frames smaller than a tile and
  odd sizes need no special case. The accumulator holds one tile's height of rows.
- **Pack.** A folder with `model.onnx` and `dust-model.json`, which pins the model's
  size and SHA-256, the tensor names, the preprocessing name and version, the tiling
  and the opset (17). A pack naming anything else is refused. The manifest's SHA-256
  identifies the model in provenance.

The app decodes such a scan as linear sRGB primaries converted to its working space;
an integration must feed the scanner's samples (`raster::scanner`) or invert that
conversion exactly, not the developed pixels.

## Measured on the first scans

On `Image 001` (Kodak Gold 200, 5184 × 3588, 3600 dpi):

- **Registration.** The infrared lies about 1.7 to 2.8 pixels **below** the visible
  image (correlation 0.92 to 0.97 around confident defects, in three windows across
  the frame; offsets are searched to ±6 pixels and a best match on the search's edge
  counts as unmeasured). Infrared Dust Removal assumes no offset and dilates by two steps, which
  doesn't cover all of that; IR labels here are shifted by each frame's measured
  offset (`registration.json`), and a frame whose offset can't be measured, or exceeds
  4 pixels, gets no IR labels.
- **Parity.** PyTorch and native ONNX Runtime 1.23.2 (the pinned release) agree within
  3 × 10⁻⁷ on one tile, a 777 × 533 frame, a 100 × 37 frame and a 1203 × 901 crop of
  the real scan, through the native tiler against its Python mirror; the predeclared
  tolerance is 10⁻⁴ with no threshold flips outside ±10⁻³ of 0.5. An untrained export
  proves deployment only.
- **Native inference.** `film-dust predict` on the whole frame, CPU, default
  threads: 9.1 s of inference, 12.9 s in all, 443 MB peak resident memory.
- **Native repair.** `film-dust heal` with Infrared Dust Removal's mask and a
  rectangular film region changed exactly the 1003 masked pixels. The mask is
  clipped to the film region; a region with any pixel beside it outside the film is
  left as scanned and reported (`at_film_edge`), since the membrane would meet the
  holder's values.

## Workflow

Inventory → split → prepare → clean sources → grain calibration → synthesis →
infrared labels → training → export with native parity → prediction → evaluation on
annotated regions → healing. The [user guide](../tools/film-dust/README.md) gives
every command. Originals are only read. Everything is written under a work folder,
which, like trained weights and private scans, stays out of the repository.

### Splits

A frame's id is its path under the collection's folder without the extension, so
equal file names in two roll folders stay two frames, and its roll is the top-level
folder it lies in (a camera scan's roll is named when it is added). Frames are
grouped by roll, else by acquisition session (scan date and film), unless
`groups.json` (frame id → group) says otherwise; byte-identical files and suspected
rescans (preview hashes within 12 of 256 bits) are merged into one group. Each film
kind is split on its own: groups go to test, then validation, toward 15% of that
kind's frames each, the rest to training, seeded and recorded with reasons. A split is
made once; `--force` keeps the old one beside it. A kind with fewer than three groups,
or no validation or test group, is marked **exploratory**: results on it are not an
independent generalization claim.

### IR labels (policy version 1)

From the native analysis before morphology (score = infrared over its 31-sample
separable median level; raw support at a strict 0.6 and a candidate 0.85 threshold;
the film region), shifted by the registration offset:

- **Defect (1):** strict-support components visible in the grayscale input (mean
  visible attenuation at least 3 × the robust local noise), not larger than 4000
  pixels, and not elongated (major/minor > 5 and ≥ 25 px long) unless a reviewer
  marked them `hair`.
- **Ignored (255):** weak candidates, a 3-pixel band around positives, 48 pixels
  inside the film's edge and everything outside it, broad components, unreviewed
  elongated components, components reviewed as `scratch`, `ambiguous` or `false`,
  and components invisible in the grayscale input.
- **Clean (0):** the rest of the film.

Frames whose plane is refused, whose registration can't be measured or exceeds
4 pixels are unusable: no label file, never an all-clean target. `--sheets` writes
crops (visible positive grey beside infrared attenuation) of the components a
reviewer should classify. Only training frames are labelled from infrared.

### Clean sources and grain calibration

`film-dust-data develop-sources --assign FOLDER=PARTITION ...` develops digital camera
RAWs natively (`film-dust develop-source`: half size, each pixel a 2 × 2 mosaic block,
white balance divided out) into linear sources named `<shoot>__<frame>`, assigns each
shoot to one partition explicitly (recorded with each source's content digest in
`sources.json`), and keeps a frame copied into another shoot's folder (the same bytes)
with its first. Sources must be photographs of scenes, never scans of film. The
generator avoids crops touching clipped pixels and replaces isolated hot pixels.

`film-dust-data grain-calibrate` measures flat 64-pixel blocks of up to 40
training-partition frames of one film kind (residual deviation in log transmission and
its lag-1 autocorrelation) and keeps the renderer's grain settings, on a grid of
Amount and Size, whose statistics fall in the measured 5th–95th percentiles (deviation
±25%, autocorrelation ±0.08); synthesis samples among those points. In the first
calibration on the HP5 Plus training rolls the residual deviation was 0.025–0.087 and
the autocorrelation 0.59–0.75, matched by 36 settings, all with Size at most 0.4.

### Synthetic pairs

`synth.py` documents the generator (version 1): a linear scene (developed RAW crops
or procedural), a logistic characteristic curve to a negative's transmission, the
renderer's grain added once in its sRGB-curve encoding through the native helper and
shared by both branches, dust, hairs and optional exemplar masks attenuating the
damaged branch only, one blur and one shared noise draw for both, 16-bit
quantization, and labels from the blurred coverage and the paired change against
local noise (weak changes ignored). Up to 12 dust specks and 4 hairs a sample; one
defect size factor per sample (`--defect-scale`, 1 at 3600 dpi, 0.3–0.45 for camera
scans). Grain-only and zero-defect samples are included and checked to hold no defect
label. Each random stream is seeded by the seed, the sample's index and the partition.
Sources take their partition from `sources.json`; exemplar masks are assigned by
hash before any augmentation. The Newson stochastic grain backend is not
implemented.

### Training and selection

`film-dust-train` records its config, seeds, replay mix, crop sampling, budget,
early-stopping rule and selection criterion in `run.json` before training. Loss is
masked BCE + Dice. Crops come from a data loader whose worker processes each draw
from a generator seeded by the run's seed and the worker's index. Fine-tuning from a synthetic checkpoint evaluates it first on the
fixed synthetic validation set; a checkpoint whose defect recall falls more than the
configured tolerance below it, or whose false positives on grain-only samples exceed
the configured limit, is never selected, and when none qualifies the summary says to
keep the initial model.

### Evaluation

Fixed regions per validation and test frame, chosen from the canonical intensity
and film extent before any prediction: one seeded random, one difficult (detail,
grain, tonal extremes), 512 pixels square, each with a label PNG to paint (0 clean,
1 defect, 2 ignored). `film-dust-evaluate` matches annotated and predicted components
one to one within 3 pixels, ignores an 8-pixel halo inside the region's edge, and
reports component recall, false detections per annotated megapixel, pixel precision
and recall, recall by size, per stratum and per group, with group-resampled
intervals when there are three or more groups. Too few defects or too little clean
area is reported as inconclusive. `--baseline` scores a difference-of-Gaussians
detector on the same regions.

## Provenance of prepared data

Every stage that reuses earlier output proves where it came from, because a reused
tensor made from other bytes silently corrupts training or evaluation:

- Native outputs are written to a partial file, synced and renamed, so an interrupted
  run never leaves a truncated file under its final name.
- `prepare` writes `prepared.json` (the file's inventory digest, camera mode and IR
  thresholds) after a frame is prepared, marks a refresh in progress before redoing one,
  and regenerates anything whose stamp doesn't match. Output without a stamp is never
  adopted.
- `develop-sources` records each source's content digest when it develops it; a source
  not recorded as developed is developed again before it is used, and file names never
  identify a frame (camera numbering wraps).
- The inventory links byte-identical files as duplicates, so a split keeps copies in one
  group.

## Lessons from the first training round

- The first synthetic set used `Pictures\Hasselblad` as clean sources; those are camera
  scans of film negatives, so real grain and dust were labelled clean. Its models
  (synthetic-only and fine-tuned) are superseded.
- On the synthetic validation set the IR fine-tune scored higher than the synthetic-only
  model (dice 0.894 against 0.872) yet found far fewer specks on held-out HP5 frames,
  which looked like real dust: synthetic scores don't choose between models; the
  annotated B&W validation regions do.
- A camera-digitized large-format negative (about 50 px/mm) was mostly missed by the
  scanner-scale model; camera scans are now their own domain with their own grain
  calibration and smaller synthetic defects.

## Not done yet

- Annotation of the validation regions, and with it any model choice, threshold or
  benchmark on real film; the test regions stay unscored until those are frozen.
- Repair-quality measurement (error inside the defect and the repair band, grain
  statistics), and the native classical baseline (the DoG baseline is Python).
- The service, saved confidence asset, Develop action and pack installation in the
  app (plan step 6), and a clean-machine no-Python installation test.
- The Newson grain backend and the FILM-R external check.
