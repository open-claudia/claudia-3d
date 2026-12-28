# Character tuning playbook

How Claudia was tuned to her reference sheet, written so the same workflow can be repeated on a **new reference character sheet**. Every command, file, parameter and number below was checked against the files in this repository on 26 December 2026 (about 17:50 PT). Where a step was still being finished when this was written, it says so.

Read alongside:

- `README.md`: how to run, rebuild and score.
- `docs/NOTES.md`: decisions, scores and known gaps.
- `CLAUDE.md`: the short rules for changing how she looks.
- `reference/canon.txt`: the character rules.

---

## 1. Overview and recommended order of operations

### 1.1 The idea

Each stage has its own small tuner. A tuner:

1. draws the **live page** in headless Chrome (WebGPU) through a persistent Node worker that speaks newline-delimited JSON,
2. lines the render up with the reference photo,
3. measures a traced outline, a mask overlap or a colour difference,
4. searches a small set of weights,
5. writes the winners to `scoring/tuned_<stage>.json`, and with `--apply` writes them into a `PHOTO_*_DEFAULTS` block in `app/claudia.js` (or, for baked stages, into the pipeline).

The score is never the last word. Every stage ends with a **visual overlay check** (section 3).

### 1.2 Order, and why

| # | Stage | Why it comes here |
|---|---|---|
| 0 | Base build: fit the head, body, rig | Everything else edits this. The ICT-FaceKit fit is run **one round only**; repeated rounds drift (`docs/NOTES.md`). |
| 1 | Profile and face geometry, plus the pixel-grid feature trace | Depth (nose, lips, chin, under-chin) sets where the eyes, mouth and skin sit in every other view. Profile weights move points along the front portrait's sight lines, so the front stays put. |
| 2 | Eyes | Eye appearance and lid shape are judged on the front crop once the head shape is settled. The eyes are also the anchor every later overlay is aligned on. |
| 3 | Clavicle and upper-chest anatomy | Body anatomy under the neckline. It must be shaped **after** the collar fit and kept inside the skin the tank leaves open. |
| 4 | Clothes | The cut depends on the body and neck shape. Clothes are cut from the unchanged body, so anatomy sculpted on the skin afterwards does not move them. |
| 5 | Hair (outline tracing) | Hair covers the head outline, ears and forehead. Tune it after the face and profile so the fringe and face edge are judged against the final face. The clip is seated on the tuned hair. |
| 6 | Multi-view skin pigmentation | Skin colour is judged on the finished head, hair and clothes, because hair shadows and the neckline change what is visible. Rebuild the photo layer from a fresh baseline after any head change. |
| 7 | Rig and neck motion polish | Motion is checked on the final mesh. Weights and roll distribution do not change the rest pose, but a rest-pose change can change how the neck bends. |
| 8 | Real-time audio-driven talking | Lip sync is judged on the final mouth and face. |
| 9 | Voice clone | Independent of the mesh. It can run in parallel at any time. |

### 1.3 Isolated staging and patch-merge workflow

`./build.sh` rewrites `app/assets/` (`claudia.bin`, `claudia.json`, `claudia.data.json`, `skin.jpg`, ...). Two tuners building in the same folder will overwrite each other's assets, and a commit taken mid-build can save a half-written binary. So each tuner works in its **own copy** of the repository.

This is how the clothes, clavicle and neck work was staged:

- `/Users/arsen/.cache/claudia-clothes`
- `/Users/arsen/.cache/claudia-clavicle`
- `/Users/arsen/.cache/claudia-neck-dev` (its `.venv` is a symlink to the repository's `.venv`)

Procedure:

1. **Snapshot the baseline** before a tuner starts. Copy the files it may touch, and record `git status --short`:

       mkdir -p /Users/arsen/.cache/claudia-<stage>/live-backup
       cd /Users/arsen/repos/claudia-3d
       git status --short > /Users/arsen/.cache/claudia-<stage>/live-backup/git-status.txt
       cp app/claudia.js pipeline/clothes.py app/assets/claudia.bin app/assets/claudia.json /Users/arsen/.cache/claudia-<stage>/live-backup/

2. **Make the isolated copy** (without `.git`, `.venv` or the 413 MB `voice-clone/`):

       rsync -a --exclude .git --exclude .venv --exclude voice-clone /Users/arsen/repos/claudia-3d/ /Users/arsen/.cache/claudia-<stage>/
       ln -s /Users/arsen/repos/claudia-3d/.venv /Users/arsen/.cache/claudia-<stage>/.venv

3. **Tune, build and test inside the copy.** `serve.mjs` and the workers pick a free port (`serve(0)`), so copies can render at the same time. The live page on port 8173 is not disturbed.
4. **Merge by patch, not by copying folders.** Diff each changed source file against the snapshot. Apply only that tuner's hunks to the live repository, then rebuild once in the live repository and run the gates in section 5.
5. **Check the merge at array level.** The clavicle copy kept `cmp_assets.py`, which loads `claudia.bin`/`claudia.json` through the manifest's `arrays` table and prints every array that differs. Use it to confirm that, for example, a skin change left the hair and clothes arrays byte-identical.
6. **Never commit while any build is running.** Wait for `./build.sh` to finish and for the gates to pass.

---

## 2. Inputs needed for a new character

| Input | Claudia's file | Used by |
|---|---|---|
| Character sheet with front, three-quarter, profile and back views, plus full body | `reference/claudia-reference-sheet.png`, `reference/claudia-face-sheet.png` | Profile, hair, skin, clothes |
| Front portrait crop | `pipeline/crop_front.png` | Eyes, score, photo face, clavicle, clothes (bust) |
| Angled portrait crops | `pipeline/crop_q1.png`, `crop_q2.png`, `crop_q3.png` | Held-out likeness checks, depth guidance |
| Side profile | `reference/side-profile.png`; the profile portrait is the sheet crop `[36:560, 2040:2304]` in `tune_profile.py` | Profile |
| Character rules | `reference/canon.txt` | Every stage (see 2.1) |
| Optional reference video with speech | `space-are-all-the-stars-in-our-galaxy.mp4` (copied to `app/live-talk/reference.mp4`) | Hair check on frame 0, talking, voice clone |
| Landmark model | `pipeline/face_landmarker.task` (MediaPipe) | Alignment, scoring |
| Face recognition models | `scoring/face_detection_yunet_2023mar.onnx`, `scoring/face_recognition_sface_2021dec.onnx` | SFace likeness |

For a new sheet, prepare the same set: a neutral front portrait, at least one three-quarter view, a profile, and full-body front, three-quarter and back views for clothes. Keep the crops at the same framing if you can. Several scripts hold Claudia-specific pixel boxes as constants, listed in each stage, and those must be re-measured.

### 2.1 Character rules to carry over (`reference/canon.txt`, `CLAUDE.md`)

- An adult in her late twenties, with an angular adult face.
- No sexualised posing.
- **No logos or text on clothes.**
- **One** clay-orange streak (#D97757) only, on her left, beside the star clip.
- A glossy black blunt bob with heavy straight bangs.
- Judge against the reference photo side by side from the same camera, face first. Look at the render; don't rely on the score alone.
- Show progress pictures at each visible step.

For a new character, write the equivalent list first and check every stage against it.

### 2.2 Camera alignment

Each portrait has its own camera, stored as `{yaw, pitch, roll, scale, x, y}`:

- **Profile:** `scoring/tuned_profile.json` → `camera`. Claudia: yaw -74.98, pitch 4.82, roll -0.13, scale 995.97, x 121.78, y 266.94. `tune_profile.py --refit-camera` refits it from the untuned model's outline and the near iris.
- **Skin:** `scoring/tuned_skin.json` → `cameras`: `front`, `three_quarter` (yaw -31.3), `side` (the profile camera) and `check` (a second three-quarter, **held out**, never fitted).
- **Hair:** `scoring/tuned_hair.json` → `cameras.three-quarter`, plus `eye_align`, a similarity transform per view that moves each render so its eyes land on the photo's eyes.

For a new sheet, refit the cameras (`--refit-camera` where the tuner has it) before fitting any weights. A wrong three-quarter yaw can fake or hide a depth error, such as the flat strip of skin beside the far eye.

---

## 3. Core methodology: tracing and visual overlays

### 3.1 Overlay types used on Claudia

| Overlay | Alignment | Colours | File |
|---|---|---|---|
| Full facial feature trace with an eye-aligned pixel grid | Eyes | Green = reference video frame 0, red = closed-mouth neutral 3D model | `renders/frame0-features-grid.png`, `renders/frame0-grid-compare.png` |
| Profile outline trace | Profile camera | Cyan = portrait outline, red = model outline (the script's legend) | `renders/profile-side-by-side.png`, `renders/profile-outline.png` |
| Hair outline overlay, before and after, four views | Eyes (`eye_align`) | Green = photo hair outline, red = model | `renders/hair-outline-overlay.png` |
| Side-view eye, cornea-aligned | Cornea / eye centre | Reference vs model | Made for the side-eye review (see 4.2) |
| Clavicle trace on an iris-aligned front crop | Iris centres (similarity transform) | Collarbone ridge, notch and three-quarter crease drawn on photo, before and after | `renders/clavicle-outline-overlay.png` |
| Three-view reference vs 3D | Per-view camera | Side by side | `renders/ref-vs-3d-3view.png`, `renders/skin-after-3view.png` |

### 3.2 How to build an eye-aligned pixel-grid overlay

1. Render the model from the reference's own camera (`node tests/render.mjs out.jpg --photo-face`, or a worker's `render` command).
2. Find the eye centres in both images. MediaPipe iris landmarks 468 and 473 are used by `scoring/score.py` and by the clavicle tracing scripts (`iris()`).
3. Compute the similarity transform (scale, rotation, translation) that maps the render's irises onto the photo's irises, and warp the render. The clavicle scripts do this in `align()`; `tuned_hair.json` stores the same kind of matrix in `eye_align`.
4. Trace the features on each image: face outline, brows, eye openings, nose, lips, hair outline. Draw the reference in green and the model in red.
5. Put a pixel grid over all three panels (reference, model, overlay) with the same spacing, so offsets can be read in grid cells.
6. Lay out reference | model | overlay, as in `frame0-features-grid.png`.

For **side views**, align on the cornea or eye centre rather than the face outline, so a tilt of the eye and brow shows up as a tilt and not as a shift.

For the **neck and clavicle**, align on the irises too, then find the tank neckline in each column (the first bright, low-saturation pixel below the chest) and trace relative to it.

### 3.3 Why metrics alone miss perceptual errors

These problems were found by looking at overlays, not by the scores:

- **Flat midface and orbital wrap (three-quarter view).** In the reference, the far eye's outer rim curves back into the head, so almost no skin shows past its outer corner. On the model a flat strip of skin shows beside the far eye. The front SFace score barely sees depth.
- **Tilted side-view eye.** Measured on the cornea-aligned overlay: the opening angle was similar (about 33.5° model vs 30.4° photo), but the whole eye and brow tilted down toward the outer corner by about 14–15°. Upper lid slope +31.3° model vs +15.9° photo; lower lid slope -2.2° vs -14.5°; outer brow slope +15.9° vs +0.9°; depth × height 29 × 18 px vs 36 × 18 px. A front-view eye score cannot see this.
- **Dark three-quarter mask seam.** The photo layer used to stop halfway across the cheek, darker than the skin around it. It showed from three-quarters and the side, not from the front.
- **Open-mouth frame-0 mismatch.** Video frame 0 has the mouth slightly open, while the model's neutral pose has it closed. Compare lip outlines with that in mind, or use a closed-mouth reference frame.
- **Scores can improve while a view gets worse.** The skin tune raised front SFace, but the held-out three-quarter check view got slightly worse on some patches (4.6).

### 3.4 The visual-inspection gate

A stage is done only when all of these hold:

1. Its own metric improved against its baseline.
2. Front SFace and landmark error (`.venv/bin/python scoring/score.py renders/<x>.jpg`) did not get worse.
3. The overlay for every relevant view (front, three-quarter, side, and frame 0 where there is video) was looked at, and no new seam, tilt, flat strip or poke-through appeared.
4. Both render modes were checked: normal and `?photoFace`.

---

## 4. Stage-by-stage playbook

### Stage 0: base build

    ./setup-pipeline.sh        # once; Python 3.11 or newer
    ./build.sh                 # rebuilds app/assets, about a minute

`build.sh` runs, from `pipeline/`: `assets.py` (head corrections, body, then `clothes.py`, `hair.py`, `ao.py`), then `bake.py` (skin, freckles, roughness), then `pack.py` (wraps the binaries as base64 JSON for the page). It stops unless the log has exactly **10** lines starting with `ao `.

For a new character, the head starts from the ICT-FaceKit fit to MediaPipe landmarks (`build1`, `lm`, `fit`, `fit2`). The fitted results are saved (`fit_good.npz`, `corr_good.npz`), so a normal rebuild skips them. `HEAD = .93` in `app/claudia.js` scales the head against the shoulders.

### Stage 1: profile and face geometry, plus the pixel-grid feature trace

**Inputs:** the profile portrait on the sheet, the front portrait, and the live model in `?photoFace` mode.

**Command:**

    .venv/bin/python scoring/tune_profile.py                  # fit and write scoring/tuned_profile.json
    .venv/bin/python scoring/tune_profile.py --refit-camera   # also refit the profile camera
    .venv/bin/python scoring/tune_profile.py --apply          # write PHOTO_PROFILE_DEFAULTS in app/claudia.js

Then rebuild the photo overlay (README):

    node tests/render.mjs renders/photo-face-baseline.jpg --plain --face-projection=pipeline/t/photo-face-projection.json
    .venv/bin/python pipeline/photo_face.py renders/photo-face-baseline.jpg pipeline/t/photo-face-projection.json
    node tests/render.mjs renders/photo-face.jpg --photo-face

**How it works** (`scoring/tune_profile.py`, worker `scoring/profile_render_worker.mjs`):

- The portrait outline is traced to a fraction of a pixel where each scan line leaves the backdrop for skin. Rows 186–191 are skipped because the far lashes cross them. The underside of the chin is traced upward.
- The face fit has 20 depth knots from forehead to chin (`depth`), 5 under-chin knots (`under`) and `mouthCorner`. Points slide along the front portrait's sight lines, so the front view stays put.
- The bob fit uses `hemFront`, `hemBack`, `lockBack`, `lockTip`, `backVolume`, `crownBack` and `fringeLift`.
- Smoothness and size penalties keep changes small. `mouthCorner` is capped at 1.6, because recessing the lip corners further changed the mouth from the front. The fringe is held, because the two portraits disagree and lifting it cost front likeness.
- One sheet pixel is about 1 mm.

**Where the parameters live:** `PHOTO_PROFILE_DEFAULTS` in `app/claudia.js`, applied live with `claudia.setProfileParams()`. `skinBump` (0.24) is the skin normal strength in photo mode.

**Claudia benchmark** (`scoring/tuned_profile.json`, outline error in sheet px):

| Part | Before | After |
|---|---:|---:|
| Forehead | 0.55 | 0.52 |
| Nose bridge | 0.48 | 0.21 |
| Nose tip and base | 0.30 | 0.31 |
| Lips | 0.37 | 0.20 |
| Chin | 0.67 | 0.18 |
| Under chin | 0.80 | 0.24 |
| All | 0.55 | 0.25 |
| Worst | 2.43 | 1.29 |

Bob: top 18.8 → 13.8, hem 11.4 → 3.2, edge 6.8 → 4.6, fringe 20.3 → 20.2.

**Pixel-grid feature trace:** after the profile fit, build the frame-0 feature grid (3.2) and check brows, eyes, nose, lips and face outline together. Pictures: `renders/profile-front-check.png`, `renders/frame0-features-grid.png`.

**Gotchas:**

- Re-measure the crop box `X0, Y0, X1, Y1 = 2040, 36, 2304, 560`, the iris `[57.5, 196.4]` and the lip corner `51.6` for a new sheet.
- Check the front view after every profile change.

### Stage 2: eye tuning

**Inputs:** `pipeline/crop_front.png`, photoFace mode.

**Command:**

    .venv/bin/python scoring/tune_eyes.py
    .venv/bin/python scoring/tune_eyes.py --rounds 3 --out scoring/tuned_eyes.json
    .venv/bin/python scoring/tune_eyes.py --start scoring/tuned_eyes.json --apply

Options: `--rounds` (default 2), `--out`, `--start`, `--report` (default `renders/eye-comparison.png`), `--render-out` (default `renders/photo-face-tuned.jpg`), `--apply`.

**How it works:** `scoring/eye_render_worker.mjs` keeps a headless WebGPU Chrome open and applies candidates live with `setEyeParams()`, with no material recompile. Candidates are scored on pixels in the eye crop `CROP = (256, 384, 384, 144)` across the iris, sclera, eyelid rim, lashes and a nose guard region. Only verified improvements are kept.

**Where the parameters live:** `PHOTO_EYE_DEFAULTS` in `app/claudia.js`. Groups:

- gaze offsets `gazePitchL/R`, `gazeYawL/R`
- iris and pupil colours and radii
- sclera and eyeball shading, lid shadows, clearcoat
- eyelid skin shading: outer corner, rim, tear duct, upper liner
- eyelid mesh shape in metres: `openL/R`, `innerShiftL/R`, `outerShiftL/R`, `lowerDropL/R`, `lowerZ`, `upperDropL/R`
- lashes: density, width, alpha, curl

**Claudia benchmark** (`scoring/tuned_eyes.json`):

| Metric | Baseline | Tuned |
|---|---:|---:|
| Loss | 14.71 | 11.41 |
| Eye region error (`eye_all`) | 18.16 | 13.48 |
| Eyelids and lashes | 17.32 | 12.61 |
| Front SFace | 0.699 | 0.734 |
| Landmark error, all | 0.79% | 0.79% |
| Landmark error, eyes | 0.74% | 0.64% |
| Iris centre error | 2.35 px | 0.99 px |

**Side-view eye check (open item):** the cornea-aligned side overlay (3.3) showed the outer corner and brow tail dropping. The suggested fix, not yet run, is a tracing tuner that lifts the side-view outer corner and brow tail, together with the midface and orbital wrap: pull the outer eye corners, lateral brow and upper cheekbones slightly back in Z. Confirm the three-quarter camera yaw first.

**Gotchas:**

- Known gaps in `docs/NOTES.md`: eyelids and face depth need work, and lashes are less full than hers.
- Judge both eyes. The left and right parameters are separate.

### Stage 3: clavicle and upper-chest anatomy

**Inputs:** the front portrait (`pipeline/crop_front.png`) and the three-quarter portrait (`pipeline/crop_q1.png`), rendered in both modes.

**Where the sculpt lives.** The live sculpt is in `app/claudia.js`: `const CLAVICLE = {...}` and `shapeClavicle(geometry)`. It runs when the `body` geometry is built, in both modes, **after** `fitNeck`, because the collar fit flattens anything the pipeline puts on the clavicle band. It moves each vertex along its normal. The `rest` attribute is copied before the sculpt, so it does not include it.

`pipeline/clothes.py`, section `# ---- clavicle outline`, holds an earlier copy of the formula. It is **off**: `scoring/tuned_clavicle.json` (or the path in `CLAVICLE_JSON`) has `on: 0`. Its values are not the live ones.

**Parameters** (metres, except `yc` which is a height in metres):

| Key | Meaning |
|---|---|
| `ridge` | Height of the collarbone ridge |
| `hollow` | Depth of the hollow above the ridge |
| `notch` | Depth of the suprasternal notch |
| `below` | Depth of the shadow just below the ridge |
| `scm` | Strength of the lower sternocleidomastoid |
| `yc` | Height of the ridge line at the centre |
| `slope`, `curve` | How the ridge line falls and curves toward the shoulder |
| `wr` | Ridge width |
| `hoff`, `hw` | Hollow offset above the ridge, and hollow width |
| `on` | 1 applies the sculpt, 0 turns it off |

**Live values** (`CLAVICLE`): ridge .0039, hollow .0035, notch .0024, below .0011, scm .0010, yc 1.4805, slope -.03, curve .08, wr .0065, hoff .010, hw .0075, on 1.

**Tank-neckline clearance:** the displacement is multiplied by a mask based on the signed distance-like value `nf` (negative inside the neck opening). It is zero where `nf` ≥ -0.004, so also in a thin margin inside the neckline, and full where `nf` ≤ -0.014. `shapeClavicle()` hardcodes the neckline shape (`rx`, `ry`, `yc`, `back`, `p`). These match `neck_rx`, `neck_ry`, `neck_yc`, `neck_back_ry`, `neck_p` in `scoring/tuned_clothes.json` but are **not read from it**, so update both after refitting the neckline.

**Tracing and measurement:** `scoring/tune_clavicle.py` traces and measures; despite its name it fits nothing. Change `CLAVICLE` by hand, then run:

    .venv/bin/python scoring/tune_clavicle.py [--no-render]

1. Renders front and three-quarter views in both modes. It writes `scoring/clavicle_worker_photoFace.mjs` and `clavicle_worker_normal.mjs` from the skin worker.
2. Aligns each render to its photo by the iris centres.
3. Front: traces each collarbone's highlight ridge and finds the suprasternal notch. Three-quarter: traces the crease under the near collarbone, over skin only so the white tank can't pull the trace to the neckline. A model crease with under half the photo's contrast counts as not found and gets no error. It also projects the sculpted groove, a check that doesn't depend on shading.
4. Writes `scoring/tuned_clavicle_metrics.json`, `renders/clavicle-after-comparison.png` and `renders/clavicle-outline-overlay.png`.

"Before" is the same page with `CLAVICLE` off. Renders go to `$CLAVICLE_CACHE`, default `~/.cache/claudia-clavicle/`. Standard mode needs `?photoFace=0`, because `?photoFace` is on by default.

**Results** (from `tuned_clavicle_metrics.json`, before → after, measured after the midface wrap in #10):

| Front view | `?photoFace` | Standard |
|---|---|---|
| Ridge error | 21.32 → 1.20 mm | 15.53 → 2.77 mm |
| Notch error | 17.20 → 8.88 mm | 7.64 → 3.62 mm |
| Ridge contrast (photo 3.89) | 1.86 → 2.37 | 5.22 → 3.54 |
| Notch depth (photo 2.46) | 2.37 → 2.99 | 3.06 → 2.55 |

| Three-quarter view | `?photoFace` | Standard |
|---|---|---|
| Crease contrast (photo 7.46) | 0.93 → 1.39 | 1.52 → 5.16 |
| Crease error | not found → not found | not found → 8.14 mm |
| Groove below the photo's crease | 2.7 mm | 12.3 mm |

**Known gaps:**

- The earlier "worse" three-quarter shadow errors (4.32 → 27.6 and 5.42 → 8.34 mm) were tracing failures (issue #8): the photo trace followed the tank neckline, and "standard" was rendering `?photoFace`.
- `?photoFace` shows no crease under the near collarbone in three-quarter, with or without the sculpt.
- Standard's crease sits low in three-quarter. Raising `yc` by 4 mm cut that error from 8.1 to 3.9 mm, but raised the front ridge error from 1.20 to 6.21 mm in `?photoFace` and 2.77 to 4.39 mm in standard, so `CLAVICLE` is unchanged.
- Three-quarter numbers are only good to a few mm. Iris alignment has a long lever here: the standard error went from 4.3 to 8.1 mm after #10 although the body didn't change. It also moves with the trace box (6.6 to 10.4 mm), which covers only 19 photo pixels.
- In `?photoFace`, ridge contrast is still well below the photo, and the notch is off by 9 mm.
- Standard shows pale lace-like patches on the lower neck, with the sculpt on or off.
- No tank-neckline clipping figure is recorded. Clearance rests on the mask above.

**Gotchas:**

- Keep the ridge inside the open neckline.
- Check normal mode as well as `?photoFace`, because `fitNeck` shapes the collar differently in each mode.
- During a rebuild the asset can be briefly incomplete, so the page may show a missing body until the build finishes.

### Stage 4: clothes tuning

**Inputs:** the portrait (bust, same camera as the render) and the front, three-quarter and back full-body tiles of the sheet.

**Commands:**

    .venv/bin/python scoring/tune_clothes.py fit                  # writes scoring/tuned_clothes.json
    ./build.sh                                                   # required after a fit
    .venv/bin/python scoring/tune_clothes.py measure [out.json]   # scores the outfit now in app/assets
    .venv/bin/python scoring/tune_clothes.py picture <before> <after> <out.png>

`picture` uses `scoring/clothes_picture.py` and the rows in `scoring/clothes_picture.json`: neckline and straps, upper body front, full body three-quarter, full body back, socks and sneakers. Result picture: `renders/clothes-after-comparison.png`.

**How it works:**

- Garment masks are cut from the photos with GrabCut.
- `Cutter` runs the tank and shorts part of `pipeline/clothes.py` on the saved body (`stage1.npz`) for each candidate.
- The cut is scored by mask overlap (IoU) and neckline/strap edge distance. Nelder-Mead is used, with a small pull toward the start so an edge moves only when the photo asks for it.
- The full-body tiles are compared between shared landmarks (chin, crotch, outer shoulders), because the body differs a little from the photo's.
- `pipeline/clothes.py` reads `scoring/tuned_clothes.json` (or `CLOTHES_JSON`).

**Parameters** (`scoring/tuned_clothes.json`):

- `geometry`: `neck_rx`, `neck_ry`, `neck_yc`, `neck_back_ry`, `neck_p` (neckline), `arm_cx`, `arm_rx`, `arm_ry`, `arm_y`, `arm_p` (armholes), `tank_hem`, `tank_ease`, `waist_side`, `waist_dip`, `leg_in`, `leg_rise`, `sock_top`, `bind_w`.
- `material`: `rib_pitch`, `rib_shade`, `rib_depth`, and colours `top`, `pants`, `shoes`, `sock` as integers.
- `fit`: the optimiser log, `[start loss, end loss, evaluations]`.

**Cloth rules:**

- **No sheen on cloth materials.**
- **No bump on the tank's edge trim.** Both drew black specks along edges (`CLAUDE.md`). In `app/claudia.js` the tank bump is faded out on the binding (`trim`).
- **No logos or text on clothes** (`reference/canon.txt`).

**Claudia benchmark** (from `/Users/arsen/.cache/claudia-clothes/m_before.json` and `m_after.json`):

| Metric | Before | After |
|---|---:|---:|
| Portrait tank overlap (IoU) | 0.697 | 0.871 |
| Neckline and strap edge error | 22.6 px | 9.2 px |
| Front tank IoU | 0.573 | 0.767 |
| Front shorts IoU | 0.573 | 0.834 |
| Tank colour error (ΔE) | 7.38 | 5.05 |
| Rib pitch, photo vs model | 7.33 vs 9.25 px | 7.33 vs 7.33 px |
| Rib contrast, photo vs model | 3.95 vs 1.08 | 3.95 vs 3.84 |
| Shorts colour error (ΔE) | 5.66 | 5.55 |

**Gotchas:**

- `docs/NOTES.md`: her torso is a little shorter against her hips than in the photo, so the tank is about 5% short of the photo's share of the outfit from the front.
- Outfit on the sheet: ribbed white crop tank, black high-waisted shorts, ribbed crew socks, off-white platform sneakers.

### Stage 5: hair tuning by outline tracing

**Inputs:** front (`pipeline/crop_front.png`), three-quarter (sheet `[39:558, 1232:1492]`), profile (sheet `[36:560, 2040:2304]`), and the talking clip's first frame as a fourth front-on check.

**Commands:**

    .venv/bin/python scoring/tune_hair.py                  # measure only
    .venv/bin/python scoring/tune_hair.py --shape          # refit geometry weights
    .venv/bin/python scoring/tune_hair.py --look           # refit shading weights (see gotcha)
    .venv/bin/python scoring/tune_hair.py --shape --apply  # write PHOTO_HAIR_DEFAULTS
    .venv/bin/python scoring/tune_hair.py --refit-camera

**How it works** (`scoring/tune_hair.py`, worker `scoring/hair_render_worker.mjs`):

- The hair is cut out of photo and render. The orange streak and star clip are found by colour.
- The render is aligned to the photo by the eyes, and the outlines are compared in millimetres: crown, outer edge, hem, fringe, face edge, streak place, streak width, clip.
- Millimetres per pixel: video .96, front .40, three-quarter .85, side 1.0. View weights: video .5, front 1, three-quarter .45, side 1 (the three-quarter portrait has a smaller head of hair).
- The shape weights are `bob` (4 × 7 grid: azimuth from front lock to nape, height from crown to hem), `crown`, `crownSide`, `lock`, `hem`, `streakTurn` and `clip`.
- What an outline can't show (tufts, streak, clip, gloss) is set by eye in the `STYLE` dict in the script.

**Clip auto-seating:** `placeClip()` in `app/claudia.js` is called after the clip is made and whenever `setHairParams()` changes the hair. When `clipSeat` is on, it moves the clip out along its normal until it rests on the hair under it (the 98.5th percentile of nearby hair depth, plus 1.5 mm). So the clip follows the bob when the bob weights change.

**Where the parameters live:** `PHOTO_HAIR_DEFAULTS` in `app/claudia.js`, applied live with `claudia.setHairParams()`. Lengths are millimetres. `HAIR_LOOK` holds the shading outside photoFace mode.

**Claudia benchmark** (`scoring/tuned_hair.json`, outline error in mm, before → after):

| Part | Front | Three-quarter | Video frame 0 | Side |
|---|---|---|---|---|
| Crown | 8.4 → 2.0 | 8.8 → 3.7 | – | 11.3 → 4.8 |
| Outer edge | 8.3 → 3.2 | 11.7 → 9.3 | 9.7 → 3.5 | 10.1 → 10.1 |
| Hem | 9.5 → 5.8 | 5.7 → 8.0 | 9.3 → 5.7 | 11.9 → 2.3 |
| Fringe | 4.0 → 3.5 | 9.9 → 8.6 | 3.1 → 3.3 | 23.3 → 21.0 |
| Face edge | 4.6 → 5.0 | 4.7 → 2.3 | 4.1 → 4.6 | 10.4 → 4.0 |
| Streak place | 10.6 → 2.7 | 21.3 → 15.4 | 12.1 → 3.0 | 3.0 → 0.5 |
| Streak width | 7.0 → 4.3 | 4.1 → 7.5 | 5.7 → 5.8 | 3.5 → 1.8 |
| Clip | 10.5 → 9.5 | 14.9 → 3.2 | 12.3 → 10.1 | 29.0 → 8.4 |

Picture: `renders/hair-outline-overlay.png`.

**Gotchas:**

- `--look` matches the photos' tones but looks flatter. The fringe in `STYLE` was picked for front likeness (`scoring/score.py`).
- Some parts got slightly worse (three-quarter hem, front face edge). Accept that only if the overlay looks right.
- Keep one streak only.
- Known gaps: the lower hair is darker and the hair outline is neater than hers.
- `?webgl` draws styled hair that is not simulated.

### Stage 6: multi-view skin pigmentation

**Inputs:** front, three-quarter and side photos, plus a held-out second three-quarter (`check`). Geometry and eyes are not touched.

**Commands** (README order):

    node tests/render.mjs renders/photo-face-baseline.jpg --plain --face-projection=pipeline/t/photo-face-projection.json
    .venv/bin/python pipeline/photo_face.py renders/photo-face-baseline.jpg pipeline/t/photo-face-projection.json
    .venv/bin/python scoring/tune_skin.py [--rounds 7] [--refit-camera] [--apply]
    node tests/render.mjs renders/photo-face.jpg --photo-face

**How it works:**

- `pipeline/photo_face.py` bakes the front portrait into the head UVs through landmarks. It keeps fine colour (freckles, pores, lips, brows), evens out the portrait's broad light, and covers the whole head instead of fading to the painted skin. The old fade ran down the cheek and jaw, where the two tones met in plain view from three-quarters and the side.
- `scoring/tune_skin.py` (worker `scoring/skin_render_worker.mjs`) compares broad skin colour at the same points of the head in each view. It fits one smooth, left-right symmetric tone over the whole head (253 control points, width 0.011 m), one gain for the body skin, and the view-angle falloff. Each fitted view has the same say.
- Front likeness is protected: `HOLD = .6` keeps the tone level across the front plane, and a round below front SFace 0.73 is penalised when the best round is picked (`LIKENESS`, `LIKENESS_COST`).
- Brightening is capped (`NECK_TOP`, `FACE_TOP`): past about 2 the red clips at 255 and the neck turns yellow.
- The "before" texture is `app/assets/photo-face.png` as committed in `b202f64`.

**Where the parameters live:**

- The tone itself is baked into `app/assets/photo-face.png` from `gain` and `centers` in `scoring/tuned_skin.json`.
- `PHOTO_SKIN_DEFAULTS` in `app/claudia.js`: `body: [0.8112, 0.8357, 0.8572]`, `lid: [1.0021, 1.014, 1.0421]`, `falloff: [0.426, 0.3367, 0.4854]` (linear RGB gains).
- **Outer-face view-angle falloff:** in photoFace mode the skin darkens as it turns away from the viewer, like under a camera flash. On the head it is limited to the outer face: `outer = max(smoothstep(.028, .055, abs(rest.x)), smoothstep(1.565, 1.54, rest.y))`. The front plane keeps the portrait's own shading. The body uses the full falloff.
- The body colour `0xbd8a77` is multiplied by `skinTone.body`.

**Claudia benchmark** (`scoring/tuned_skin.json`; before = old skin with the new hair and clothes):

| View / area | ΔE before → after | dL before → after |
|---|---|---|
| Side, whole face | 11.0 → 5.9 | -9.8 → -4.2 |
| Side, cheek and jaw | 12.0 → 5.6 | -10.8 → -3.8 |
| Side, jaw | 13.3 → 4.7 | -14.4 → -4.8 |
| Side, neck | 9.4 → 9.0 | -0.1 → -4.7 |
| Side, chest and shoulders | 6.2 → 6.9 | +2.1 → -5.9 |
| Three-quarter, whole face | 5.5 → 4.3 | -1.7 → +0.6 |
| Three-quarter, cheek and jaw | 6.0 → 4.0 | -3.5 → +0.1 |
| Three-quarter, jaw | 8.0 → 3.1 | -7.3 → -1.0 |
| Front, whole face | 3.4 → 3.4 | +1.8 → +2.4 |
| Front, jaw | 4.0 → 5.8 | +2.1 → +5.5 |
| Front, neck | 7.0 → 4.3 | +7.2 → +2.3 |
| Held-out check, whole face | 6.4 → 7.0 | +4.6 → +6.5 |

Front likeness: SFace 0.7248 → 0.7309, landmark error 1.0519% → 0.9661%. Picture: `renders/skin-after-3view.png`.

**Gotchas:**

- Remaining trade-offs: the front jaw is slightly brighter than the photo, the side neck and shoulders read darker, and the held-out check view did not improve.
- Rebuild the photo layer from a fresh baseline after any head change.
- `tune_skin.py --apply` writes both the texture and the defaults block.

### Stage 7: rig and neck bending, motion polish

**Problem reported:** the neck bends unnaturally, and the top part of the neck bulges as she shifts left and right.

**Cause:** the motion capture rolls the neck while the head is held level, so the neck turns under the jaw and slides out sideways.

**Fix:** `followHead(amount)` in `app/claudia.js`. `gaze()` calls it after levelling the head and adding the look turn (40% neck / 60% head), nod and tilt. It:

1. reads the neck's and head's world rotations (`YXZ` order),
2. rolls the neck toward the head's roll by `amount` (`neckFollow`, default 1: all of it),
3. turns the neck toward the head's yaw by `neckYawFollow` (default 0.5: half), leaving neck pitch alone,
4. restores the head's world orientation, so the head still faces the same way.

`neckFollow = 0` turns it off, yaw share included. It is also skipped when `frozen` is true: the compare view, and `app/live-talk.js`, which sets its own neck/head split.

**Results** as reported in issue #4 (before → after):

| Clip | Upper-neck sideways shift | Max roll |
|---|---|---|
| Idle sway | 40.4 → 5.2 mm | 8.8° → 0.4° |
| Talk | 50.3 → 3.4 mm | 15.5° → 0.3° |

The script and exact definitions behind these are not in the repository. A separate headless check of the current code (`neckFollow` 0 → 1, `?photoFace`, one pass of each clip) gave:

- Max neck-to-head roll difference: idle 8.6° → 0.0°, talk 15.1° → 0.0°.
- Side-to-side range of the upper-neck skin's centre in the head's frame (`h_skin` vertices at rest height 1.515–1.545 m): idle 15.7 → 1.3 mm, talk 6.6 → 0.6 mm.

The roll figures agree closely. The shift figures show the same improvement but **not the same millimetres**, so don't compare them with each other.

The issue also gives neutral front SFace 0.74, unchanged. A frozen neutral pose skips `followHead()`, so the fix cannot change it; the 0.74 itself is not recorded in the repository.

Picture: `renders/neck-bend-comparison.png`.

**Earlier measurement scripts** (not in the repository) are in `/Users/arsen/.cache/claudia-neck-dev/neck/`: `probe*.mjs`, `seq.mjs`, `idle_scan.mjs`, `grid.mjs`, `measure.py`, `bulge.py`.

**Stress test to run before accepting a neck fix:**

1. Idle clip over a full cycle, with close-ups of the upper neck from front and three-quarter.
2. Look left and right (yaw ±30°, ±50°), with and without pitch.
3. Pitch up and down, roll, and combined turns.
4. Talking playback, because speech nods add motion.
5. Both normal and `?photoFace` modes.

Check for bulges, pinches, creases and the head sliding off the neck. Compare neck width per height band against rest.

### Stage 8: real-time audio-driven talking

**Offline track (teacher):**

    pipeline/talk.sh clip.mp4 [--text "..."]

This runs `uv run pipeline/audio_talk.py` (speech to a 24 fps face track: Whisper words, espeak-ng phones, phoneme CTC alignment, loudness for vowel opening, pitch for brows and nods), then `pipeline/talk_stage.py` (framing and backdrop from the reference video), then `node tests/render_talk.mjs`, then ffmpeg. It writes `renders/talk-claudia.mp4` and `renders/talk-side-by-side.mp4`, and scores with `scoring/talk_sync.py`.

**Streaming model (student):** `pipeline/live_talk_train.py`.

    uv run pipeline/live_talk_train.py pipeline/t/talk/speech/LibriSpeech app/live-talk

- Input: 40 log-mel bands every 10 ms (400-sample window, 512-point FFT, 60–7600 Hz), scaled by a running speech level.
- Network: linear 40 → 64, two GRU layers of 128, linear to 11 mouth channels: `jaw, lower, upper, stretch, smile, funnel, pucker, seal, press, roll, tuck`. `seal` and `tuck` are logits.
- It sees only `AHEAD` frames past the moment it draws. The shipped model uses `ahead: 8`.
- Training data: Mini LibriSpeech read speech (CC BY 4.0). Every ninth speaker is held out. No picture and no part of the demo clip is used. 4000 steps, about an hour on this Mac.
- Output: `app/live-talk/net.bin` (177,611 weights) and `net.json`.
- The shipped weights are a later fine-tune of pass 2: `--warm app/live-talk --steps 1500 --lead 1 --closure 3` on 2 CPU threads, over 1,839 of the set's 2,608 lines (all held-out speakers complete).

**Held-out score** (the page's own `listener.js`, room noise between lines, speakers it never trained on):

    .venv/bin/python scoring/live_talk_eval.py pipeline/t/talk/speech/lessons.pt [--speakers 1088,19,2428,3576,5789,7367]

`--speakers` is only needed when `lessons.pt` lacks some speakers.

| 6 speakers, 358 lines | Pass 2 | Now |
|---|---:|---:|
| Lips apart in silence, share of time | 20.9% | 0.5% |
| m, b, p closures hit | 77.8% | 82.6% |
| f, v lip-on-teeth hit | 68.2% | 77.3% |
| False m, b, p closures a minute | 12.1 | 15.2 |
| Mouth trails the teacher | 7 ms | 0 ms |
| Jaw / lip-gap correlation | 0.741 / 0.639 | 0.735 / 0.646 |

**Against the reference clip** (real-time Chrome run, drawn with the hair strands hidden; lag in 24 fps frames):

| | Before | After |
|---|---:|---:|
| Open | 0.695, lag 0 | 0.759, lag 0 |
| Width | 0.718, lag 1 | 0.737, lag 0 |
| Jaw | 0.625, lag 1 | 0.664, lag 0 |

**Browser:** `app/live-talk.html` with `app/live-talk.js`. `app/live-talk/ear.js` is an AudioWorklet that sends 16 kHz mono in 10 ms pieces. `listener.js` runs the network. The played sound is held back by `HOLD = .17` s so she can hear it first, and lips arrive `LEAD = .065` s early. The page uses the photo face unless `photoFace=0`. Controls: Play, Use my mic, Open a file, and "Live from sound" vs "Prepared track".

**Test:**

    node tests/live_talk.mjs [log.json] [--track] [--picture=page.png]

It plays the clip in real time in `live-talk.html?photoFace` and reports frame rate, lateness, network time, mic check, outside requests and errors. `pipeline/t/talk/lv.sh` turns the log into `renders/talk-live-side-by-side.mp4` and runs `talk_sync.py`.

**Claudia benchmark:**

| Mouth timing vs reference video | Open corr | Width corr | Jaw corr |
|---|---:|---:|---:|
| Offline track (`sync.json`) | 0.840 | 0.781 | 0.826 |
| Live, earlier pass (`live_sync.json`) | 0.530 | 0.638 | 0.493 |
| Live, pass 2 (`pass2-live-sync.json`) | 0.617 | 0.685 | 0.630 |

- Pass 2 runtime test: answers late by 0.043 s, network 1.14 ms per 10 ms piece, mic works, 0 errors, 0 outside requests. Headless frame rate 16–21 fps.
- Earlier real-time pass: late by 0.310 s.
- Held-out speaker correlation with the teacher (pass 2 `net.json`): jaw 0.798, lower 0.740, upper 0.709, stretch 0.733, smile 0.743, funnel 0.671, pucker 0.582, seal 0.593, tuck 0.561. The previous model (`ahead: 6`) had jaw 0.779, seal 0.515, tuck 0.450.

**Gotchas:**

- The live model is speaker-independent, so a new character does not need retraining unless the mouth shapes change.
- Check the closed-mouth rest between phrases, and the lip closures on p, b and m. `listener.js` closes the mouth 0.3 s into a pause.
- Software rendering without a GPU spends nearly all its time on the hair strands. For mouth-only scoring, hiding them takes a frame from seconds to tens of milliseconds.
- Frame 0 of the reference has a slightly open mouth (3.3).

### Stage 9: Supertonic 3 voice clone (WebGPU)

Folder: `voice-clone/` (413 MB, untracked). Read `voice-clone/README.md`.

**Reference audio:** `voice-clone/ref_raw.wav`, 9.44 s, mono, 44.1 kHz (same as `samples/reference-clip.wav`). The reference line is "Every star you can see belongs to our own galaxy. All of them. The others are simply too far away to pick out."

**Setup:**

    cd voice-clone
    uv venv -p 3.12 venv && uv pip install --python venv/bin/python torch torchaudio torchvision onnxruntime onnx onnx2torch onnxslim transformers speechbrain soundfile librosa faster-whisper webrtcvad-wheels numba resampy tqdm && uv pip install --python venv/bin/python --no-deps torchcrepe resemblyzer

**Steps** (Supertone did not release its style encoder, so the style is recovered by gradient descent through the frozen public ONNX models, converted to PyTorch):

    venv/bin/python invert.py --init web/assets/voice_styles/F1.json --out f1 --steps 1200   # stopped by hand; f1_600 was used
    venv/bin/python invert2.py --init runs/f1_600.json --anchor web/assets/voice_styles/F1.json --out g2 --steps 400 --lr 4e-4 --spk .5 --pitch .05 --prior .5 --syn 5 --mos 0.1
    venv/bin/python fit_dp.py runs/g2_400.json claudia.json

1. `invert.py`: start from preset F1 and match WavLM-Large layer 4 and 6 statistics and the ECAPA speaker embedding of the clip.
2. `invert2.py`: more steps with varied sentences, plus pitch match, a UTMOS naturalness term and a pull toward F1.
3. `fit_dp.py`: refit `style_dp` to her speaking rate.
4. Check with `ev2.py` and `wer3.py`: similarity on sentences and encoders not used in tuning, and Whisper word errors. `say.py style.json out.wav "text" [steps] [speed]` synthesises offline.

**Output:** `claudia.json`, a Supertonic 3 voice style (`style_ttl` [1,50,256], `style_dp` [1,8,16]). It works anywhere F1.json works, and does not fit Supertonic 1 or 2. `web/claudia.json` is identical.

**Offline WebGPU demo:**

    node voice-clone/web/serve.mjs        # http://localhost:8190/
    cd voice-clone/web && PW_FROM=../../tests/x.js node test.mjs ../webgpu-test "Any line"

The test drives headless Chrome with WebGPU, speaks each line twice, saves `webgpu-N.wav`, and prints the backend, outside requests and errors. Saved outputs: `webgpu-test/webgpu-1.wav`, `webgpu-2.wav`; samples in `samples/`.

**Rules:** model weights are OpenRAIL-M (`web/assets/LICENSE`). Label the speech as AI-generated when publishing it. Only clone a voice you have the right to use.

---

## 5. Verification and release gates

Run these in the live repository after merging, and only when no other build is running.

1. **Rebuild:**

       ./build.sh

   It must finish without "Stopped: expected 10 contact-shadow arrays". Check `pipeline/t/assets.log` if it stops. `build.sh` replaces `app/assets`, so copy or commit that folder first if you may need to go back.

2. **Render test, both modes:**

       node tests/render.mjs renders/check-normal.jpg --plain
       node tests/render.mjs renders/check-photoface.jpg --photo-face

   Each prints JSON with `outsideRequests` and `errors`. Both must be empty, and the exit code must be 0. `tests/render.mjs` records page errors; `tests/live_talk.mjs` records page errors and console errors.

3. **Live talk test** (if talking files changed):

       node tests/live_talk.mjs pipeline/t/talk/live.json

4. **Likeness:**

       .venv/bin/python scoring/score.py renders/check-photoface.jpg

   SFace 0.363 or more counts as the same person. Other photos of her on the sheet score 0.59 to 0.68. Scores move by about 0.01 with image size.

5. **Three-view visual diff:** front, three-quarter and side, reference beside render, in both modes, plus the overlays from section 3. Look at the render; don't rely on the score alone.

6. **Array-level check** after a merge: confirm that stages you did not mean to change (for example hair and clothes arrays) are byte-identical to the snapshot.

7. **Offline check:** the page must not request anything outside its folder. three.js is in `app/vendor/`.

### Git commit hygiene

- Commit only after the build and both render tests pass.
- Include source, tuned JSON, rebuilt assets and docs together, so the assets match the source.
- Review untracked files before adding them. At the time of writing these were untracked: the tuner scripts and JSON (`scoring/tune_*.py`, `scoring/tuned_*.json`, `*_render_worker.mjs`, `scoring/clothes_picture.*`), overlay pictures in `renders/`, landmark caches `pipeline/crop_*.png.lm.npy`, and `voice-clone/`.
- `voice-clone/` is 413 MB, mostly model weights in `voice-clone/web/assets` (380 MB), and is not in `.gitignore`. Keep it out of commits unless it is meant to be tracked. If it is tracked, consider Git LFS or tracking only the scripts, `claudia.json` and the web page.
- Don't commit experiment folders from `/Users/arsen/.cache/`.

---

## 6. Quick reference

| Stage | Script / command | Worker | Parameters live in | Claudia benchmark |
|---|---|---|---|---|
| Profile and face geometry | `.venv/bin/python scoring/tune_profile.py [--apply] [--refit-camera]` | `scoring/profile_render_worker.mjs` | `PHOTO_PROFILE_DEFAULTS`, `setProfileParams()` | Outline error 0.55 → 0.25 px, worst 2.43 → 1.29 px |
| Eyes | `.venv/bin/python scoring/tune_eyes.py [--rounds N] [--start f] [--apply]` | `scoring/eye_render_worker.mjs` | `PHOTO_EYE_DEFAULTS`, `setEyeParams()` | Loss 14.71 → 11.41; SFace 0.699 → 0.734; iris centre 2.35 → 0.99 px |
| Clavicle | `.venv/bin/python scoring/tune_clavicle.py [--no-render]` (measures only) | `scoring/clavicle_worker_photoFace.mjs`, `clavicle_worker_normal.mjs` | `CLAVICLE` in `app/claudia.js` | Front ridge error 21.32 → 1.20 mm (`?photoFace`), 15.53 → 2.77 mm (standard) |
| Clothes | `.venv/bin/python scoring/tune_clothes.py fit \| measure \| picture`, then `./build.sh` | `scoring/clothes_render_worker.mjs` | `scoring/tuned_clothes.json` → `pipeline/clothes.py` | Portrait IoU 0.70 → 0.87; front tank 0.57 → 0.77; shorts 0.57 → 0.83 |
| Hair | `.venv/bin/python scoring/tune_hair.py [--shape] [--look] [--apply] [--refit-camera]` | `scoring/hair_render_worker.mjs` | `PHOTO_HAIR_DEFAULTS`, `setHairParams()`, `placeClip()` | Front crown 8.4 → 2.0 mm; side hem 11.9 → 2.3 mm; side clip 29.0 → 8.4 mm |
| Skin | `.venv/bin/python scoring/tune_skin.py [--apply] [--refit-camera] [--rounds N]` | `scoring/skin_render_worker.mjs` | `scoring/tuned_skin.json` → `pipeline/photo_face.py`; `PHOTO_SKIN_DEFAULTS` | Side jaw ΔE 13.3 → 4.7; three-quarter jaw 8.0 → 3.1; front SFace 0.725 → 0.731 |
| Neck motion | No script in the repository | headless Chrome probes | `followHead()`, `neckFollow`, `neckYawFollow` in `app/claudia.js` | Idle upper-neck shift 40.4 → 5.2 mm, talk 50.3 → 3.4 mm (issue #4) |
| Offline talking | `pipeline/talk.sh clip.mp4` | `tests/render_talk.mjs` | `pipeline/t/talk/track.json` | Open corr 0.840, width 0.781, jaw 0.826 |
| Live talking | `uv run pipeline/live_talk_train.py pipeline/t/talk/speech/LibriSpeech app/live-talk`; `node tests/live_talk.mjs` | browser GRU in `app/live-talk/listener.js` | `app/live-talk/net.bin`, `net.json` | Pass 2 live: open 0.617, width 0.685, jaw 0.630; late 0.043 s |
| Voice clone | `invert.py`, `invert2.py`, `fit_dp.py`, `ev2.py`, `wer3.py` | `voice-clone/web/test.mjs` | `voice-clone/claudia.json` | Style recovered; WebGPU demo runs offline |
| Scoring | `.venv/bin/python scoring/score.py render.jpg`; `.venv/bin/python scoring/talk_sync.py ref.mp4 render.mp4` | – | – | Same-person threshold 0.363 |
| Gates | `./build.sh`; `node tests/render.mjs out.jpg [--plain]` | – | – | 10 `ao` lines; 0 errors; 0 outside requests |

### Checklist for a new reference character sheet

1. Collect the inputs in section 2 and write the character rules.
2. Make the front, three-quarter and profile crops, and re-measure the hardcoded crop boxes and landmark points.
3. Build the base, then run stages 1 to 7 in order, each in its own isolated copy, merging by patch.
4. After each stage: rebuild, run both render tests, score, and inspect the overlays.
5. Set up talking (stage 8) and, if a voice reference exists and may be used, the voice clone (stage 9).
6. Run the release gates and commit.
