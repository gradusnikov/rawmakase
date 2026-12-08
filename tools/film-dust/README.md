# film-dust: user guide

Experimental dust and hair detection for monochrome film scans, from the visible
image alone, with repair by RAWmakase's own healing. This is the practical guide:
setting up, the order to run things in, what each command writes, and how to
annotate. The design, the frozen input contract and the measurements are in
[docs/film-dust.md](../../docs/film-dust.md).

There are two halves:

- **`film-dust`**, a native Rust program. Everything a scan passes through when it is
  actually cleaned runs here, with no Python: reading the scanner's samples,
  tiling, the ONNX model, and healing.
- **`film_dust`**, a Python package for development only. It inventories scans,
  makes splits, labels, synthesizes training pairs, trains, exports model packs
  and scores predictions. It never decodes a scan itself: it calls the native
  program for that.

Nothing here touches your original scans. Every command reads them and writes
into a work folder of your choosing (`WORK` below), which never belongs in the
repository, and neither do trained weights.

## Setup

```sh
# The native program (from the repository root).
cargo build --release -p film-dust

# The ONNX Runtime the app pins (1.23.2), fetched and checked against its SHA-256.
python3 packaging/onnxruntime.py linux x86_64 ~/ort ~/ort/notices
export RAWMAKASE_ORT_LIB=~/ort/libonnxruntime.so

# The Python tools; `train` brings PyTorch and ONNX, `test` brings pytest.
cd tools/film-dust/python && pip install -e '.[train,test]'
```

The Python tools find the native program in `target/release` (or `target/debug`),
else through `FILM_DUST_BIN`. `predict` and `run-tensor` find the runtime through
`--runtime`, else `RAWMAKASE_ORT_LIB`, else beside the program.

## What a scan must be

`film-dust` reads, and refuses anything else with the reason:

- a **SilverFast TIFF** whose first page is 16-bit RGB or grey without an ICC
  profile, declared linear by SilverFast (`HDRScan="Yes"`, `Gamma="1"`) and a
  negative (`Negative="Yes"`); an HDRi file's infrared page is read too;
- a **SilverFast DNG** ("RAW" scan) whose raw image is uncompressed 16-bit
  `LinearRaw`, with nothing rescaling or cropping it, declared the same way.

With `--camera`, `canonical`, `predict` and `heal` also read a **camera RAW of a
negative** (a negative photographed in a holder). That is experimental and outside
the model's contract; see [Camera-digitized negatives](#camera-digitized-negatives).

```sh
film-dust inspect SCAN.tif SCAN.dng        # one JSON line per file: size, channels, negative, infrared
```

## Cleaning a scan

```sh
film-dust predict SCAN.dng --model PACK --out OUT/predict
film-dust heal SCAN.dng --mask OUT/predict/confidence.tif \
  --film-region film.json --out OUT/heal
```

`predict` writes:

| File | What it is |
|---|---|
| `confidence.tif` | Full-resolution 16-bit confidence, 0 to 65535 for 0 to 1 |
| `confidence.npy` | The same as float32, with `--float` |
| `overlay.png` | A positive rendering, at most 2048 pixels long, marking pixels at or above `--threshold` (0.5) in red |
| `provenance.json` | The input, the model's id, version and SHA-256, the tiling, the provider, the runtime, the timings, and whether the input was within the contract |

`heal` takes the mask, cuts it at `--threshold` (0.5), grows it by `--dilation`
steps (2), keeps it inside the film region, and repairs each region with a donor
patch of nearby film or by diffusion. It writes `healed.tif` (16-bit, the scan's
own linear values, same size and orientation), `healed.npy` (float), the
`repair_mask.npy` actually used, and `heal.json`. It refuses to heal anything when
the mask covers more than `--max-coverage` (2%) of the film, and leaves a region
touching the film region's edge as scanned (the repair would take the holder's
values); `heal.json` and the terminal say how many.

The film region is explicit, never guessed: a JSON file with either a rectangle or
a polygon, in the scan's upright pixel coordinates.

```json
{"rect": [40, 40, 4920, 3288]}
{"polygon": [[40, 40], [4920, 40], [4920, 3288], [40, 3288]]}
```

`healed.tif` is linear scanner data, not an edited image: open it in RAWmakase as
you would the original scan.

## The development workflow

Run these in order. Each writes into `WORK`. `prepare`, `develop-sources` and
`synthesize` can be rerun after an interruption: finished work is skipped and
unfinished work redone (see [Resuming](#resuming-and-provenance)); `split` is made
once and refuses to run again.

```sh
D=film-dust-data

# 1. What you have: one inventory of every scan, with its film kind and roll.
$D inventory ~/Pictures --out WORK/inventory.json --include plustek-color 2026-04-27 2026-05-16
$D inventory-camera --inventory WORK/inventory.json \
   --roll "C-Hasselblad/2026-05-15=/mnt/c/.../Hasselblad/2026-05-15" ...

# 2. Split once, by roll, separately for each film kind.
$D split --inventory WORK/inventory.json --out WORK/split.json

# 3. Canonical model inputs for every frame; infrared analysis and registration
#    for frames with an infrared plane. Add `--visible` to also save 16-bit RGB
#    `visible.npy` for 3-channel IR training.
$D prepare --inventory WORK/inventory.json --work WORK [--visible]

# 4. Clean scene sources for synthesis: digital camera RAWs, one partition per shoot.
$D develop-sources --out WORK/sources --assign \
   "/path/to/shoot-A=train" "/path/to/shoot-B=validation" "/path/to/shoot-C=test"

# 5. Grain calibration on training frames, per film kind.
$D grain-calibrate --work WORK --inventory WORK/inventory.json --kind silver-bw --out WORK/grain-silver.json
$D grain-calibrate --work WORK --inventory WORK/inventory.json --kind camera-bw --out WORK/grain-camera.json

# 6. Synthetic pairs: clean scene → negative → grain → dust (training and validation).
#    Pass `--color` for 3-channel colour negative pairs.
$D synthesize --out WORK/synth/scanner-train --partition train --count 3000 --seed 11 \
   --sources WORK/sources --grain-calibration WORK/grain-silver.json --jobs 24
$D synthesize --out WORK/synth/camera-train --partition train --count 3000 --seed 13 \
   --sources WORK/sources --grain-calibration WORK/grain-camera.json --defect-scale 0.3 0.45 --jobs 24
$D synthesize --color --out WORK/synth/color-scanner-train --partition train --count 2000 --seed 91 \
   --sources WORK/sources --grain-calibration WORK/grain-color.json --jobs 24

# 7. Labels from infrared, for training frames with a usable plane.
$D label --work WORK --sheets

# 8. Train, export, predict, evaluate.
film-dust-train --config WORK/train-syn.json
film-dust-export WORK/runs/syn/best.pt --out WORK/packs/syn --runtime "$RAWMAKASE_ORT_LIB"
film-dust predict SCAN.dng --model WORK/packs/syn --out WORK/pred/syn/<frame id>
$D crops --work WORK --partition validation
film-dust-evaluate --regions WORK/regions/validation/regions.json \
   --annotations WORK/regions/validation/annotations --split WORK/split.json \
   --predictions WORK/pred/syn --out WORK/eval-syn.json
```

### 1. Inventory

`inventory` reads every TIFF and DNG under a folder (or only its top-level folders
given with `--include`), records each file's header facts, a digest, SilverFast's
film facts and the native reader's verdict, and sorts each frame into a **film
kind**: `silver-bw` (traditional silver B&W, the target), `chromogenic-bw`, `color`
or `unknown`. A frame's **id** is its path under the folder without the extension,
and its **roll** is the top-level folder it is in, so keep one roll per folder.

`inventory-camera` adds camera-digitized negatives as the kind `camera-bw`; each
`NAME=FOLDER` is one roll, and frames are `<NAME>/<file name>`. Byte-identical files
anywhere in the inventory are linked as duplicates, so a split keeps copies together.

### 2. Split

Rolls are kept whole: a roll's frames are never in two partitions. Within each film
kind, rolls go to test, then validation, toward 15% of frames each, and the rest to
training. A kind with fewer than three rolls (the colour scans, today) goes entirely
to training and is marked **exploratory**. The split is made once: rerunning refuses,
and `--force` keeps the old file beside the new one. `--groups groups.json` (frame id
→ group) overrides the rolls when a folder doesn't match a roll.

Never look at test-frame results before the model, label policy and threshold are
frozen: once you do, they are development data.

### 3. Prepare

For each frame: `WORK/canonical/<id>/intensity.npy`, the model's exact input
(float32, upright, full resolution) with `meta.json`; for frames with an infrared
plane also `WORK/ir/<id>/` (the infrared score, film region and raw support) and
`WORK/registration/<id>/registration.json` (how far the infrared sits from the
visible image, measured around confident defects, with overlay PNGs). Thresholds:
`--strict` 0.6, `--candidate` 0.85.

### 4. Clean sources

Synthetic pairs start from **digital colour photographs**: never scans of film,
whose grain and dust would be labelled clean. `develop-sources` develops each RAW
natively at half size (an average of each 2 × 2 sensor block: low noise, no
demosaic artefacts) into `WORK/sources/<shoot>__<frame>/linear.npy`, and records
in `WORK/sources/sources.json` which partition the whole shoot belongs to. A RAW
copied into another shoot's folder is recognised by its content and stays with its
first shoot; moving a shoot to another partition needs `--reassign`, and only
before any synthetic set was made from it. `--limit N` takes at most N frames a
shoot.

### 5. Grain calibration

`grain-calibrate` measures the grain of flat areas on training frames of one film
kind and keeps the renderer's grain settings whose statistics fall in the measured
range. Calibrate each kind on its own: a scanner at 3600 dpi and a camera at about
50 px/mm see the same film's grain very differently.

### 6. Synthesis

Each sample: a crop of a clean source mixed to grey, turned into a negative's
transmission, grain added once, then copied into a clean and a damaged branch; dust
and hairs only on the damaged branch; the same blur and noise for both; exact labels
from the defect coverage. `--defect-scale LO HI` sizes defects for another sampling
than 3600 dpi (camera scans: 0.3 to 0.45). Every random choice comes from the seed,
the sample's index and the partition, so `--jobs` never changes the result.
`WORK/synth/<set>/` holds one `.npz` per sample, `samples.jsonl` with every sample's
parameters, and `config.json`.

### 7. Infrared labels

For training frames with an infrared plane: `WORK/labels/<id>/labels.npy` (0 clean,
1 defect, 255 ignored) after shifting the infrared by the frame's measured
registration. A frame whose plane was refused, or whose registration can't be
measured or is over 4 pixels, gets no labels: never an all-clean frame.

With `--sheets`, `WORK/review/<id>/` holds a crop of each uncertain component
(elongated, broad or invisible in the grey input) and a `review.json` to fill in:

```json
{"1234_567_42": "hair", "2210_88_310": "scratch", "901_1500_7": "dust"}
```

Values: `dust`, `hair`, `scratch`, `ambiguous`, `false`. Then pass them back with
`label --review review.json` (frame id → that frame's dictionary). Only verified
hairs become defects; scratches and ambiguous structures stay ignored.

### 8. Training, export and prediction

`film-dust-train --config FILE` trains the compact U-Net. A config names its
synthetic sets, its infrared data and their mix, crop size, batch, steps, learning
rate, data-loading `workers`, the validation sets, the selection metric and its
patience, and for a fine-tune (`"init": "runs/syn/best.pt"`) the guards that keep
it from getting worse on grain:

```json
{"seed": 0, "out": "runs/syn", "model": {"base": 16, "depth": 4}, "workers": 12,
 "crop": 256, "batch": 16, "steps": 10000, "lr": 1e-3,
 "data": {"synthetic": ["synth/scanner-train", "synth/camera-train"], "mix": {"synthetic": 1, "ir": 0}},
 "augment": {"exposure": [0.8, 1.25]},
 "validation": {"synthetic": ["synth/scanner-validation", "synth/camera-validation"],
                "every": 500, "patience": 6, "select": "dice"}}
```

`WORK/runs/<run>/` gets `run.json` (everything decided before training), `best.pt`,
`last.pt` and `summary.json`. Paths in a config are relative to the config's folder.

`film-dust-export CHECKPOINT --out PACK` writes the pack the native program runs
(`model.onnx`, `dust-model.json` pinning its size and SHA-256) and checks it against
the native runtime on a tile, odd-sized frames and, with `--real intensity.npy`, a
crop of a real scan. It refuses the pack when they differ by more than 10⁻⁴;
`parity.json` has the numbers.

## Annotating validation and test regions

Synthetic scores don't decide which model is better on real film: annotations do.
`crops --partition validation` picks two 512-pixel regions per validation frame,
before any model has seen them: one at random on the film and one difficult (fine
detail, grain, very light or dark areas). Frames added to the split later (a new film
kind) get theirs with `crops --partition validation --extend`; regions already chosen,
and their labels and reviews, are left as they are.

Annotate in the browser:

```sh
film-dust-data annotate --work WORK --partition validation --reviewer NAME
# then open http://127.0.0.1:8765/
```

Each region is framed in at least 1536 pixels of the scan around it, at its own
pixels; `F` shows the whole frame and the minimap shows where you are. Only the framed
box is labelled. Label values:

| Value | Meaning | In the page |
|---|---|---|
| 0 | clean film | (nothing) |
| 1 | dust or hair | red |
| 2 | ignore: scratches, things you can't decide, defects cut by the box's edge | yellow |

Tools: a brush, a polygon, and grow, which outlines the dark mark you click (its
tolerance on `,` `.` or Alt+wheel, a pixel of margin by default). `Enter` saves and
marks the region reviewed, `C` marks it all clean and moves on, `S` saves a draft.
`I` switches positive and negative, `A` sets the levels from the box, `Z` undoes,
holding `Space` hides the labels. The key list is in the page. Paint every dust speck
and hair you can see, the small ones too; leave real detail (stars, reflections,
catchlights, texture) clean. The page never shows a model's prediction.

The queue starts with a starter set that takes the rolls in turn, so a first score
(`film-dust-evaluate --partial`) is balanced across rolls. Every save is logged in
`annotations/annotate.log`. A review is bound to the label, the region and the frame's
prepared source; changing any of them asks for the review again.

Annotate validation regions first: they choose the model, threshold and repair
settings. Paint the test regions only once those are frozen, and score them once.
`film-dust-evaluate` reports component recall, false detections per annotated
megapixel and pixel precision and recall, by stratum (random, difficult) and by
roll, with intervals when there are three rolls or more; `--baseline WORK/canonical`
scores a simple difference-of-Gaussians detector on the same regions.

### The eye guard

A repair must never touch an eye. `eyes-pick` shows each frame of a partition whole: click
the centre of every eye (Enter saves, X marks a frame without eyes). `eyes-regions` turns
the clicks into boxes, painted in `annotate --partition eyes-validation` with 1 (red) on
the eye's white, iris and catchlights:

```sh
film-dust-data eyes-pick --work WORK --partition validation      # http://127.0.0.1:8767/
film-dust-data eyes-regions --work WORK --partition validation
film-dust-data annotate --work WORK --partition eyes-validation --reviewer NAME
```

### Choosing an operating point, and the locked test

A model's operating point (`operating.py`) pins its pack by digest, with the confidence
threshold and a component filter: a detection is kept only when its darkest pixel lies
`min_contrast` local grain deviations below its background. Choose it on validation,
freeze it once (`operating.freeze`), then score it:

```sh
film-dust-evaluate --regions WORK/regions/validation/regions.json \
    --annotations WORK/regions/validation/annotations --split WORK/split.json \
    --predictions WORK/preds/MODEL --canonical WORK/canonical \
    --operating-point WORK/operating-point-v1.json --out report.json
```

The test is scored once, after that. Declare a subset of test regions beforehand (a
seeded, roll-balanced choice, written as its own region set such as `regions/test-locked`),
annotate it completely (`annotate --partition test-locked`), predict on those frames only,
and score it with the frozen operating point.

### Looking at whole frames before and after

```sh
film-dust-data compare --work WORK [--partition validation]      # http://127.0.0.1:8770/
```

Each frame is healed on demand from a model's saved confidence through the native repair
path, kept in memory only. Hold Space for before, M outlines the repairs, the wheel zooms
to the scan's own pixels, the number keys switch models.

## Camera-digitized negatives

A negative photographed in a holder is read with `--camera`: the RAW is developed at
full size and scaled by one gain for the whole frame, so that its brightest film
(99.5th percentile) lands at `--camera-level` (0.85), where a scanner's clear film
sits. No per-tile adjustment. `provenance.json` and `heal.json` record the gain and
`within_contract: false`. Use a film region that covers only the negative, not the
holder:

```sh
film-dust predict NEG.CR2 --camera --model PACK --out OUT/predict
film-dust heal NEG.CR2 --camera --mask OUT/predict/confidence.tif --film-region film.json --out OUT/heal
```

Models trained only on scanner data miss much on camera scans; train with a
`camera-bw` synthetic set (calibrated on camera rolls, `--defect-scale 0.3 0.45`).

## Resuming and provenance

Long runs get interrupted. Rerunning a command continues it, and never reuses
output it can't prove belongs to the input:

- The native program writes every file as `<name>.partial.<ext>`, syncs it and
  renames it, so a file under its final name is always complete.
- `prepare` writes `WORK/canonical/<id>/prepared.json` (the file's digest, camera
  mode and thresholds) when a frame is done, and redoes any frame whose stamp is
  missing or different: a replaced file, another threshold, or a run that stopped.
- `develop-sources` records each source's content digest; a source without one is
  developed again before it is used.

To run a long pipeline safely, run it in its own terminal (not one tied to an
editor or agent session), with output to a log file.

## Disk use

For about 700 frames at 3600 dpi and 250 camera scans: canonical inputs about
56 GB, developed sources about 42 GB (566 photographs), infrared analysis about
16 GB, each synthetic sample about 1.3 MB. Canonical inputs, infrared analysis and
sources can always be made again from the originals; delete a superseded synthetic
set or run rather than keeping it.

On WSL, the Linux disk is a file on the Windows drive (`ext4.vhdx`) that grows as
you write and doesn't shrink when you delete. Keep an eye on that drive's free
space; to give space back, shut WSL down (`wsl --shutdown`) and compact the file
(`Optimize-VHD -Mode Full`), or let it shrink by itself
(`wsl --manage <distribution> --set-sparse true`).

## Tests

```sh
cargo test -p rawmakase-dust -p film-dust
cd tools/film-dust/python && python3 -m pytest -q    # RAWMAKASE_ORT_LIB enables the export parity test
```
