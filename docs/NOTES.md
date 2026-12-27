# Notes, 26 December 2026

## What Arsen asked for
1. Rebuild the workflow in the shared video (`reference/shared-video.mp4`, a Blender character) with claudia.gallery, three.js and WebGPU, showing progress along the way.
2. "quality is low", then "make it beautiful". The reference photo is the standard.
3. A face similarity score.
4. An export that runs fully on their own computer. This folder is it. It matches the second version of the cloud page, https://claude.ai/artifact/8Gm6NNh4cQtPhMRB4YFbLq, except that three.js loads from `app/vendor/`.

## How she is built
- Face: ICT-FaceKit fitted to MediaPipe landmarks from the sheet (`build1`, `lm`, `fit`, `fit2`). Run one round only; repeated rounds drift. The fitted results are saved, so a normal rebuild skips these steps.
- `assets.py`: head shape corrections, body, then `clothes.py`, `hair.py` and `ao.py` (contact shadows).
- `bake.py` and `photo.py`: skin, with colour and freckles projected from the reference photo. `tone.json` sets the skin tone. The body colour in `app/claudia.js` (0xbd8a77) must be kept matching it.
- `clips.py`: CMU motion capture to `motion.bin`. `pack.py`: wraps the binaries as base64 JSON, which the page reads.
- `app/claudia.js`: `HEAD = .93` scales the head against the shoulders. About 96,000 hair strands from 16,000 simulated guides.
- The raw ICT-FaceKit shape files (387 MB) are left out because `ict.npz` holds all their data. To rerun `build1.py`, copy `FaceXModel` from https://github.com/ICT-VGL/ICT-FaceKit into `pipeline/fk/`.

## Face score
SFace similarity to the photo, 0.363 or more counts as the same person. This is the method in storyflow's `scripts/h3/identity_measure.py`.

| | Score |
|---|---|
| First version | 0.10 |
| Current version | 0.33 |
| Current shape with the first version's painted skin | 0.12 |
| Other photos of her on the sheet | 0.59 to 0.68 |

- On 500 pairs from the public LFW set, different people averaged 0.09 and peaked at 0.30, and the same person averaged 0.65.
- Two ArcFace models gave about 0.19 for the current version, against 0.49 to 0.62 for the other sheet photos. They aren't included here (435 MB).
- Scores move by about 0.01 with image size.

## Outfit
Matched to the reference sheet: ribbed white crop tank, black high-waisted shorts, ribbed crew socks, off-white platform sneakers. The coat is unchanged.
- `scoring/tune_clothes.py` fits the cut to the photos and scores it; sizes and colours are in `scoring/tuned_clothes.json`. Run `./build.sh` after changing either.
- Overlap with the photo's outline: tank 0.87 in the portrait (was 0.70) and 0.77 full front (was 0.57), shorts 0.83 (was 0.57).
- Her torso is a little shorter against her hips than in the photo, so the tank is about 5% short of the photo's share of the outfit from the front.

## Skin tone with ?photoFace
The photo layer used to stop halfway across the cheek, darker than the skin around it. It now covers the whole head, with one smooth tone fitted by `scoring/tune_skin.py` to the front, three-quarter and side photos (`scoring/tuned_skin.json`).
- Skin darkens as it turns away from the viewer, like under the photographer's flash (`PHOTO_SKIN_DEFAULTS.falloff`). The front plane of the face is left out: darkening it cost 0.05 of likeness.
- Side jaw colour error 13.3 to 4.7, three-quarter jaw 8.0 to 3.1 (CIEDE2000). Front SFace 0.725 to 0.731.
- The texture's brightening is capped: past about 2 its red clips and the neck turned yellow.

## Known gaps
- Mouth shape is slightly worse than in the first version. Eyelids and face depth need work; the sheet's angled photos (`crop_q1` to `crop_q3`) can guide depth.
- Lashes are less full than hers, the lower hair is darker, the hair outline is neater, and the coat fabric is smooth.
- Suggested next step, not yet approved by Arsen: mouth, then eyelids, then depth, re-scoring after each change.

## Checked on Arsen's Mac, 26 December 2026
- 60 frames a second in Chrome (WebGPU, 2224 px wide canvas), standing and dancing, with outside requests blocked.
- `setup-pipeline.sh` has been run with Python 3.12. A full rebuild takes about a minute and draws an identical picture, though some asset files differ in their last digits from the cloud build.
- The page opens on the Bust view. The lower coat button is partly buried in the skirt.
