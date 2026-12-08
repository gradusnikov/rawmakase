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
- **Model input.** Two contracts are supported:
  - `scanner-intensity-transmission` version 1 (1-channel `[N, 1, H, W]`): scanner
    intensity `(r + g + b) / (3 × 65535)` for RGB, `v / 65535` for grayscale, in `f32`.
  - `scanner-rgb-transmission` version 1 (3-channel `[N, 3, H, W]`): planar linear RGB
    normalized by `65535` in `f32`; grayscale scans are replicated to `[I, I, I]`.
  Neither applies per-tile or per-frame levels, and the infrared plane is never an input.
- **Network.** `[N, 1, H, W]` or `[N, 3, H, W]` float in, `[N, 1, H, W]` confidence
  (sigmoid) out, named in the pack's `dust-model.json`. The network's own first step is
  inside the ONNX graph: a fixed log of transmission for 1-channel models, and log-luma
  plus log-chroma `[L, log R − log G, log B − log G]` for 3-channel models (so
  monochrome `[I, I, I]` maps to `[L, 0, 0]`, opaque dust shifts `L` while leaving local
  chroma flat, and an orange mask becomes a constant chroma offset).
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

`synth.py` documents the generator (version 3): a linear scene (developed RAW crops
or procedural), a logistic characteristic curve to a negative's transmission, the
renderer's grain added once in its sRGB-curve encoding through the native helper and
shared by both branches, defects attenuating the damaged branch only, one blur and one
shared noise draw for both, 16-bit quantization, and labels from the blurred coverage
and the paired change against local noise (weak changes ignored). Each sample is drawn
on a canvas wider than the crop, so defects centred outside it still reach in.

Defects come from a physical model (`defects.py`): counts per mm² of the dust and hair
families drawn from the annotation densities of the FILM-AA training scans, sizes in
mm, a sharp or (a quarter of them) soft defocus, and a share of shapes taken from
FILM-AA exemplars instead of procedural blobs and strands (`--exemplars`,
`--exemplar-share`). The exemplar library (`exemplars.py`, extractor 3) cuts each
annotated FILM-AA artifact from its scan as a soft attenuation mask, refusing
scratches, artifacts at a scan's edge or overlapping another annotation, and keeps
the masks' digests; scans are partitioned by scan (train, validation, test), and the
data stays local (its licence for training is the owner's call). One defect size
factor per sample (`--defect-scale`, 1 at 3600 dpi, 0.3–0.45 for camera scans).

A separate population of broad soft defects (large, strongly defocused blobs and
fibres, `--broad-density` per mm²) is off by default; its size and blur are drawn
together so most keep a dark core, and density 0 makes a control set that pairs pixel
for pixel with a set that has them. Settings are validated before anything is written;
`config.json` records the resolved defect model and `samples.jsonl` each sample's file
digest, which training verifies. Grain-only and zero-defect samples are included.
Each random stream is seeded by the seed, the sample's index and the partition.

### Training and selection

`film-dust-train` records its config, seeds, replay mix, crop sampling, budget,
early-stopping rule, selection criterion, guard and the identity of every training
and validation set (with each sample file verified) in `run.json` before training.
Loss is masked BCE + Dice. Crops come from a data loader whose worker processes each
draw from a generator seeded by the run's seed and the worker's index.

Each validation set is scored on its own as well as pooled. The checkpoint is chosen
by the `primary` sets only (`select: "macro"`: the mean dice of the primary sets that
hold defects, each counted once); stress sets are reported, never selected on. A
fine-tune is compared with its initial model by a guard that must be stated (`null`
opts out explicitly): pooled recall and grain false positives, and per set recall and
precision drops and a grain false-positive factor. A checkpoint failing any bound is
never selected, its failures are recorded, and when none qualifies the summary says
to keep the initial model. Every validated checkpoint is kept for a choice on real
regions.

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

Regions are annotated in `film-dust-data annotate`, a page on 127.0.0.1 that shows
each region framed in at least 1536 pixels of native context and the whole frame,
never a model's prediction. Its queue alternates rolls, so the first regions are a
roll-balanced starter set that can be scored early (`--partial`). A review is bound to
the label's digest, the region and the frame's prepared source; it reads `changed`
after any of them changes and `unbound` when the source stamp is missing. Frames added
to a split later (the camera-digitized rolls) get regions by the same rule with
`crops --extend`, leaving earlier regions and reviews as they are.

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

## Lessons from rounds 4 to 7

- Real shapes matter: trained with 70% FILM-AA exemplar shapes, a model found held-out
  real dust and hair clearly better than one trained on procedural shapes only (dice
  0.64 against 0.56 at scanner scale, 0.67 against 0.63 at camera scale), at the same
  budget.
- Camera scans show large, dark, soft blobs and rods the models missed. Training on
  the broad soft population found them in synthetic data (dice 0.24 → 0.87 on a stress
  set) and some on a real frame, but repaired twice as much clean film, including an
  oil lamp's glowing chimney: on a negative a dense highlight looks locally like opaque
  out-of-focus dust. A higher threshold doesn't help (the errors are confident).
  Without infrared, large soft blobs are therefore suggestions to confirm, not
  automatic repairs, and a repair of one must cover its whole halo. Broad training is
  paused until real validation can judge it.
- A selection score pooled over all validation pixels let a crowded stress set choose
  the checkpoint; hence per-set scoring, primary sets and per-set guards.
- Pixel error against a clean twin charges a faithful refill (other grain) as much as
  an unrepaired faint tail; the repair benchmark reports core and tail errors and a
  low-frequency error apart.
- Clipped highlights were missing from the clean sources (synthesis avoided every crop
  touching one), so catchlights and glints never appeared as clean film. Adding them
  (`--clipped-highlights small`) barely changed firing on highlights (10–13% in every
  arm), didn't reduce real eye repairs, and cost about 5 points of camera recall:
  generic glints are locally indistinguishable from small dust (round 6).
- 435 real specks measured on the Plustek colour roll with infrared (heal, then the
  visible attenuation 1 − original / healed), calibrated by sham repairs on clean film
  (q99 thresholds stable to ±2% leaving any frame out, about 1% held-out exceedance) and
  each accepted by a person, became a scanner dust library (`--scanner-library`). Half
  of eligible exemplar shapes from it didn't raise HP5 recall and again cost camera
  recall (round 7). Both treatment arms lost camera recall where their controls didn't;
  all runs were single-seed.
- The validation labels miss faint specks: in a blinded spot-check, 57% of the HP5
  detections scored false were judged real dust (0% of random clean points), 37% on
  camera scans. Raw false detections overstate the false repairs, and a better model can
  look worse; models are compared by a blinded review of the spots where only one fires.
- Most whole-frame detections are grain clumps: a frame gets a few dozen real repairs
  and a few hundred grain-sized ones. A component contrast filter is the cheapest
  precision gain (below).

## Version 1 result

Model `r4-mixed` (round 4: 70% FILM-AA exemplar shapes, joint scanner and camera
training) at a frozen operating point (`operating-point-v1.json`, `operating.py`):
confidence 0.5, and a detection kept only when its darkest pixel lies at least 4 local
grain deviations below its background. Chosen on the 228 annotated validation regions
(142 HP5 on 71 frames in 2 rolls, 86 camera on 43 frames in 3 rolls; 275 annotated
defect components after water stains and an undecidable stroke were set to ignore, of
which the scorer counts 254 — 61 HP5, 193 camera — clear of the regions' edges and of
ignored pixels):

| | HP5 recall | HP5 false / MP | Camera recall | Camera false / MP |
|---|---|---|---|---|
| v1 (r4-mixed, contrast ≥ 4) | 0.672 | 9.6 | 0.782 | 22.9 |
| r4-mixed, no filter | 0.738 | 16.2 | 0.803 | 29.5 |
| Difference-of-Gaussians baseline | 0.885 | 889 | 0.446 | 894 |

The filter removes about 40% of HP5 and 22% of camera false detections for 6.6 and 2
points of recall, and lowers eye damage (below). Per roll, HP5 recall is 0.83 and 0.68
(no filter); camera recall 0.72–0.94, with false detections from 11 to 56 per MP (the
highest on a roll of backlit foliage, whose sky gaps look like dust on a negative).
Validation counts include unannotated real specks, so true false repairs are lower: for
r4-mixed without the filter, about 5–7 per MP on HP5 and 12–19 on camera scans.

**Locked test** (scored once, after the operating point was frozen): a subset of 36
regions declared before any model saw a test frame (9 per test roll), annotated as
completely as possible.

| | HP5 recall | HP5 false / MP | Camera recall | Camera false / MP |
|---|---|---|---|---|
| v1 | 2 of 3 | 9.5 | 0.704 (69/98) | 21.5 |
| r4-mixed, no filter | 2 of 3 | 12.9 | 0.724 | 23.3 |
| Difference-of-Gaussians baseline | 3 of 3 | 541 | 0.653 | 439 |

The HP5 test rolls hold only 3 defects in their 18 regions: inconclusive. The camera
result rests mostly on one roll (92 of 98 defects; 63 found there). On camera scans v1
finds a little less than on validation at the same false-detection rate.

**Eye guard.** On all 114 validation frames the eyes were marked (268 eyes on 80 frames)
and their white, iris and catchlights painted (136 regions). r4-mixed's repairs touch 15
of the 135 regions with eye pixels (1,995 px), mostly catchlights; with the v1 filter 11
(1,707 px). Every later model touched as many or more.

**Limits of version 1.**

- Preview before healing, with a way to exclude repairs: catchlights and small highlights
  are sometimes repaired, and a frame gets far more small repairs than real dust.
- No silent automatic repair of large soft blobs without infrared; on a negative they
  look like dense highlights (a lamp's glow). Their repair, when confirmed, must cover
  the whole halo.
- HP5 faint-speck recall is about 0.67 at the v1 operating point; the test can't
  confirm it.
- The contrast filter is in the offline tools only; the app's repair path doesn't apply
  it yet.
- FILM-AA's licence for training is the owner's decision; its data stays local.

## Round 8: unified 3-channel RGB + monochrome (`v2`, `r8-rgb-syn`)

Extending the contract and U-Net to 3-channel linear RGB (`scanner-rgb-transmission` v1,
in-graph `[L, log R − log G, log B − log G]` transform) enables visible-light dust
detection on both monochrome and colour negatives without infrared:

- **Synthesis (`synthesize --color`):** developed Canon RAWs and procedural scenes retain
  RGB, pass through randomized per-channel characteristic curves and C-41 orange masks,
  receive independent per-channel native grain, and share achromatic dust attenuation.
- **Training (`in_channels: 3`):** warm-starting from 1-channel `r4-mixed` copies channel
  0 (log-luma) and zeros chroma channels 1–2 for exact step-0 equivalence on monochrome,
  with `channel_exposure`, `chroma_dropout` and `channel_permute` augmentations.
- **Two arms (4000 steps, cosine `lr 5e-4`, 50/50 scanner/camera mono + colour synthetic):**
  - `r8-rgb` mixed 15% real `plustek-color` IR frames (`visible.npy`): cut same-roll real
    colour false detections by ~60% (95.2 → 39.3 false/MP at 46/48 recall) and lowered
    the eye guard to 9/140, but the scanner-only IR share diluted camera-scale training
    and dropped `camera-bw` recall (0.782 → 0.560).
  - `r8-rgb-syn` (`mix.ir = 0`, purely synthetic mono + colour) passed every per-set
    guard (`best.pt` at step 3500; ONNX parity `max_abs = 2.97 × 10⁻⁵`, 0 flips across
    all 5 fixtures including a 901 × 1203 real Kodak Gold crop) and strictly dominated v1
    at the same operating point (`operating-point-v2.json`, threshold 0.5, contrast ≥ 4):

| Model (contrast ≥ 4) | HP5 recall | HP5 false / MP | Camera recall | Camera false / MP | Eyes (/140) | Real colour* (recall / false per MP) |
|---|---|---|---|---|---|---|
| v1 (`r4-mixed`, 1-ch) | 0.672 | 9.6 | 0.782 | 22.9 | 11 (904 px) | 0.958 (46/48) / 95.2 |
| `r8-rgb` (3-ch + 15% IR) | 0.639 | 5.2 | 0.560 | 11.1 | 9 (955 px) | 0.958 (46/48) / 39.3 *(same roll)* |
| **v2 (`r8-rgb-syn`, 3-ch)** | **0.672** | **7.2** | **0.782** | **20.7** | **11 (873 px)** | **0.958 (46/48) / 84.6** *(zero-shot)* |

*\*Exploratory check on 11 held-out `plustek-color` IR frames (178.15 MP, 48 defects);
independent multi-stock colour rolls remain needed for a colour generalization claim.*

## Review tools

`film-dust-data annotate` (validation, test and eye regions), `eyes-pick` (marking eyes
on whole frames), `compare` (whole frames before and after a model's repair, healed on
demand through the native path), and the blinded review pages built in the work folder
(spot-checks and paired disagreement reviews, each bound to the generation of spots it
shows).


## Not done yet

- The service, saved confidence asset, Develop action, pack installation and the contrast
  filter in the app (plan step 6, deferred), and a clean-machine no-Python test.
- Hard negatives that teach catchlights in context (real eyes inside the training crop),
  or more context for the model, if the eye guard must go lower.
- Multiple training seeds, to tell a real loss of camera recall from noise.
- The native classical baseline (the DoG baseline is Python), the Newson grain backend
  and the FILM-R external check.

## Possible future improvements

- **Supervised second-stage verifier (reflections, highlights, and eyes).** Zero-shot
  vision models (Qwen2.5-VL-7B and SigLIP-2) did not separate scene reflections or eye
  catchlights from dust (the visual-semantic prior leans toward "dust" on B&W scan crops).
  The highest-leverage precision upgrade is a small supervised verifier trained on
  ~600–800 explicitly labelled two-class (`dust` vs `reflection / highlight / eye / not
  dust`) detections sampled from training rolls across both B&W and colour:
  - include both a tight local crop and a wide context crop (~512–640 px) in RGB
    (monochrome replicated to `[I, I, I]`) plus the candidate mask and scalar metadata
    (area, local contrast, peak confidence);
  - run a fast CPU linear probe on frozen multi-scale SigLIP-2 features first as a
    signal check, then ship a compact dual-scale masked CNN as an optional second ONNX
    stage;
  - gate on frozen validation via training-roll LORO: ≤1.5–2 pp recall drop on both HP5
    and `camera-bw`, ≥35% veto rate on clean held-out reflections, and eye guard strictly
    below v1/v2 (<11/140, target ≤7).
- **Independent multi-stock colour evaluation and low-ratio real IR training.** Round 8
  showed that 15% real colour IR frames cut real colour FPs by ~60% (`r8-rgb`: 39.3 vs
  95.2/MP) but diluted camera-scale recall. Next steps:
  - scan or collect 2–3 additional colour rolls across different C-41 stocks (plus
    camera-scanned colour negatives) to build independent colour validation and test sets;
  - test a low real-IR share (2–5%) and/or downsampled IR crops matching camera sampling
    (~50 px/mm) with a per-set camera recall guard to capture the real-colour FP drop
    without losing `camera-bw` recall;
  - explore an RGB-aware post-filter (checking chroma consistency alongside luma
    `min_contrast`, since opaque dust attenuates R, G and B together while tinted scene
    highlights shift chroma).
- **Wider Stage 1 receptive field and colour synthesis realism.** Adding a dilated
  bottleneck or multi-scale context branch to `DustUNet` could let Stage 1 reject
  backlit foliage sky-gaps and catchlights directly. In `synth.py --color`, modelling
  mild inter-layer dye crosstalk, chromatic aberration on scanner edges, and occasional
  emulsion-side tinted scratches could further close the synthetic-to-real colour gap.
- **Native contrast filter and interactive UX.** Porting `operating.py`'s local contrast
  filter into `rawmakase-dust` (with an optional sensitivity/threshold control) brings
  v2's offline precision directly into RAWmakase, paired with preview-and-exclude UI and
  explicit confirmation for broad defocused blobs.
- **Clean-room weights for public redistribution.** Before publishing weights broadly,
  decide on FILM-AA licensing or train an alternative clean-room pack using only
  owner-scanned IR dust libraries (expanded across multiple rolls/stocks) and procedural
  defect shapes.
