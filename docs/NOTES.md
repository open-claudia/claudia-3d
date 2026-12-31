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
- `app/claudia.js`: `HEAD = .87` scales the head against the shoulders. About 96,000 hair strands from 16,000 simulated guides.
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
Matched to the reference sheet: ribbed white crop tank, black high-waisted shorts, ribbed crew socks, off-white platform sneakers. The coat is not on the sheet; see below.
- `scoring/tune_clothes.py` fits the cut to the photos and scores it; sizes and colours are in `scoring/tuned_clothes.json`. Run `./build.sh` after changing either.
- Overlap with the photo's outline: tank 0.87 in the portrait (was 0.70) and 0.77 full front (was 0.57), shorts 0.83 (was 0.57).
- Her torso is a little shorter against her hips than in the photo, so the tank is about 5% short of the photo's share of the outfit from the front.

## Coat tailoring (issue #22)
- Sleeves are rounded about the arm bones (`pipeline/clothes.py`), not offset from the muscles. The collar is smoothed and thinner. The notch on the lapels is shallower.
- The skirt in `app/claudia.js` smooths the simulated cloth, then adds shallow rounded folds. The coat's large noise bumps are gone.
- The smoothing and folds may only move the skirt outward from the simulated cloth. Moving it inward let her shorts and thigh show through in Wave.
- Still visible: a ledge at the hips where the skirt starts, and a dark gap inside the collar tips.

## Skin tone with ?photoFace
The photo layer used to stop halfway across the cheek, darker than the skin around it. It now covers the whole head, with one smooth tone fitted by `scoring/tune_skin.py` to the front, three-quarter and side photos (`scoring/tuned_skin.json`).
- Skin darkens as it turns away from the viewer, like under the photographer's flash (`PHOTO_SKIN_DEFAULTS.falloff`). The front plane of the face is left out: darkening it cost 0.05 of likeness.
- Side jaw colour error 13.3 to 4.7, three-quarter jaw 8.0 to 3.1 (CIEDE2000). Front SFace 0.725 to 0.731.
- The texture's brightening is capped: past about 2 its red clips and the neck turned yellow.

## Midface wrap (issue #1)
Her outer eye sockets, temples and upper cheeks sat too far forward, which left a flat strip beside the far eye in three-quarter view. `pipeline/midface.py` slides them back along the front portrait's sight lines by up to 8.2 mm and lifts the brow tails by up to 4.6 mm. `scoring/tune_midface.py` fits both (`scoring/tuned_midface.json`).
- Strip beside the far eye 6.8 to 4.6 px (photo 2.7). Side view: upper lid +29.2 to +25.3 degrees (photo +16.9), lower lid -12.6 to -13.4 (photo -16.1), outer brow +17.7 to +9.2 (photo +1.8), eye height over depth 0.77 to 0.70 (photo 0.55). Profile outline unchanged.
- Front SFace 0.736 to 0.734; averaged over seven small shifts 0.742 to 0.730. Closing the strip further (3.7 px) dropped it to 0.722, so the outermost part of the wrap is held back (`EASE`).
- Score the finished page, not the tuner's own pose: the two disagreed by about 0.01 to 0.02.
- `tests/render.mjs` without `--photo-face` now asks for `photoFace=0`. The page turns photoFace on by default, so a "fresh baseline" already had the photo on it and a rebuilt overlay scored 0.52.

## Navel (issue #26)
The body mesh has points about 1 cm apart there, too coarse for a navel, so `app/claudia.js` draws it in the skin material: a shaded hollow about 10 by 16 mm with a soft fold above, at `NAVEL_Y` = 1.112 m, just above the shorts as on the sheet. No asset rebuild. It changes the lighting and shade only, not the outline, and the clay layer view doesn't show it.

## Known gaps
- The strip beside the far eye and the side-view lid and brow angles are closer but not at the photo yet.
- Mouth shape is slightly worse than in the first version. Eyelids and face depth need work; the sheet's angled photos (`crop_q1` to `crop_q3`) can guide depth.
- Lashes are less full than hers, the lower hair is darker, the hair outline is neater, and the coat fabric is smooth.
- Suggested next step, not yet approved by Arsen: mouth, then eyelids, then depth, re-scoring after each change.

## Checked on Arsen's Mac, 26 December 2026
- 60 frames a second in Chrome (WebGPU, 2224 px wide canvas), standing and dancing, with outside requests blocked.
- `setup-pipeline.sh` has been run with Python 3.12. A full rebuild takes about a minute and draws an identical picture, though some asset files differ in their last digits from the cloud build.
- The page opens on the Bust view. The lower coat button is partly buried in the skirt.

## Coat clipping her shorts (issue #21)
Black shorts showed through the grey coat at the front of the skirt, the inner thigh and the back waist. Before and after: `progress/issue-21-r2-*.jpg`.
- The skirt's thigh colliders were thinner than the shorts: radius at the hip .112 to .125 m (`legs()` in `app/claudia.js`).
- A raised thigh still hit what never collides: the skirt's pinned row and the bottom of the coat shell. Both are now moved sideways out of the thighs (`clearThighs`, `clearCoat`), about 0.7 ms a frame.
- Do the coat's push on the CPU. A `positionNode` version drew the hem somewhere else than the same maths on the CPU and opened the seam with the skirt; the cause wasn't found.
- Below 1.14 m the coat shell is at least 6.5 mm from the body's triangles at rest and uses the body's bone weights (`pipeline/clothes.py`).
- The sleeve mask on her skin now stops below y 1.09. It had cut a wedge out of each thigh.
- Looks different: the coat is 23 to 29 mm wider across the hips when standing.
- Still open: in Bow up to 56 shorts edges still cross the coat at the front waist, inside the fold. Sub-pixel specks can show at the coat/skirt seam.

## Body under the clothes (issue #28)
Before, the skin under the tank, shorts, socks and shoes was cut away, so taking them off showed holes.
- `body` is now the whole body. It carries how far each point lies inside each garment (`body.under`, `body.base`); `app/claudia.js` hides it only while that garment is worn.
- `bra` and `briefs` are a plain base layer, shown only without the tank or shorts, so she is never bare. Keep them in any render you share.
- Set `parts.top`, `parts.pants` (shorts), `parts.trousers`, `parts.socks` or `parts.shoes` invisible to take it off, or call `dress()`; the rest follows (`layers()`). Without shoes she drops 36 mm, the height of the platform soles.
- Skin has two sets of contact shadows: `body.ao` clothed, `body.bare` with nothing worn.
- The body mesh can take no more vertex attributes: WebGPU allows eight buffers, and a ninth draws the whole frame black. `under` and `extra` are both full (four values each).
- `node tests/body.mjs out.jpg --hide=top,pants,shoes` draws front, three-quarter, side and back.

Known before this change and still there: with `?photoFace=0`, a jagged colour edge where the head meets the neck.

## Wardrobe (issue #29)
The Wear tab swaps each slot live: top (tank or none), bottom (shorts, trousers or none), socks, sneakers, outer (coat, jacket or none). Compare: `progress/14-wardrobe.jpg`.
- Order, inner to outer: skin, bra and briefs, tank, shorts or trousers over socks, shoes, coat or jacket.
- The bra and briefs have colour swaps and no off switch. The issue lists them as removable; this keeps her never bare.
- `trousers` and `jacket` are built in `pipeline/clothes.py`. The part called `pants` is still the shorts.
- Clipping is handled per case in `app/claudia.js`: the skin, tank and trousers are hidden where an outer layer covers them, and the coat skirt's leg capsules grow by 14 mm over trousers. A new garment needs its own rule.
- The jacket is a plain cropped shape with banded edges: no collar, pockets or zip.
- Reproduce: `node tests/body.mjs out.jpg --wear=trousers,jacket` (or `coat`, with `--clip=walk --at=1.4`).

## Bangs, streak and star clip (issue #23)
All in `app/claudia.js`; no asset changed. Compare: `progress/13-bangs-streak-clip.jpg` (photo, before, after).
- Fringe: smaller tufts, each guide's end trimmed by a different amount (`bangFeather`), and tips that thin out.
- Streak: darker and lighter locks and a soft white highlight, so it shades like the black around it.
- Star clip: moved to where the photo has it, bedded in the hair, which the hair shader presses down under it (no strands across its face) and shades beneath it.
- Sheet view against main with #20, software WebGPU on Linux (no real GPU): SFace 0.72 to 0.72 with photoFace, 0.34 to 0.34 without. Without it, landmark error went 1.2% to 1.4%, mostly brows; cause not checked.
- Still five arms, as in the photo. `reference/canon.txt` says eight.

## Lower face width (issue #2)
`shapeLowerFace` in `app/claudia.js` narrows the chin (6%), mid-jaw (2.5%) and lips (3.5%), at runtime, in both modes. No asset rebuild.
- Check with `.venv/bin/python scoring/measure_lower_face.py renders/lower-face.jpg`. It compares against hand-traced jaw edges (`scoring/lower_face_trace.json`) of the sheet portrait and video frame 0.
- Against the sheet, after the midface wrap (#10): chin tip +12.0% to +5.1%, chin +2.7% to -3.0%, lower jaw +1.1% to -2.4%, mouth +5.8% to +3.0%.
- Frame 0's lower face is about 8% narrower than the sheet's, so she is still wider than frame 0 (chin tip +22%).
- Profile outline error 0.25 to 0.26 px. SFace, mean of 7 small shifts: 0.739 to 0.726 with `?photoFace`, 0.370 to 0.343 without.
- Not fixed: the bottom of the chin sits about 2 mm low and keeps a slight knob. Raising it fixed the front but moved the under-chin profile by up to 2 px.
- MediaPipe's irises wander by a pixel or two between renders, so absolute chin gaps are only good to about 4%. Changes are steadier, because before and after share one alignment.

## Frozen pose on the floor (issue #40)
The frozen pose (Compare with her sheet, and `tests/body.mjs`) reset the hips and spine but kept the mocap legs, so she leaned with her feet in the air. The legs now go back to rest too. Compare: `progress/15-frozen-feet.jpg` (before, after, live Stand).
- Lowest point under each foot, left and right. Sneakers: 73 and 27 mm before, 0 and 0 after (live Stand -4 and 2). Barefoot: 83 and 36 mm before, 0.6 and 0.6 after (live 3 and 8).
- Reproduce: `node tests/body.mjs out.jpg --y=.8 --dist=5.8` (add `--hide=shoes` for barefoot, `--clip=idle --at=.6` for live Stand). It prints `clearanceMm`.
- The Compare view's picture is unchanged, pixel for pixel: the legs are out of frame.

## Thigh cutouts under the open coat (issue #43)
The mask that hides her arms inside the coat sleeves also caught both thighs, so the skirt showed through as two black strips, with briefs or shorts. #37 did not change it. #34's height limit on that mask (y 1.09) fixed it.
- Check: `node tests/thighs.mjs out.jpg` (add `--webgl`). It fails if the mask removes thigh pixels: about 6300 before #34, 0 after.
- Compare: `progress/16-thigh-cutouts.jpg`.
## Proportions (issue #42)
`pipeline/shape.py` reshapes the finished rest-pose body, garments and skirt anchors in one pass, so layers keep their spacing. No joint moves. Compare: `progress/16-proportions-*.jpg`.
- Arsen chose a smaller head over wider shoulders: `HEAD` went from .93 to .87 and the shoulder width is unchanged. This overlaps issue #27.
- The trapezius rises up to 9 mm, the waist is up to 7.5% wider and 3.5% deeper, the hips 3% wider, and the thighs, calves and arms have some taper.
- (Issue #51 replaced this shape at runtime.) The neck flares 28 mm a side at its base, like her sheet (`NECK_FLARE` in `app/claudia.js`, mirrored in `fit_neck`). Only the sides move: moving the front made a jagged ridge where the head mesh meets the body. Compare: `progress/16-proportions-neck.jpg`.
- Neck width on the sheet camera, chin to collar, in pixels: 257, 259, 262, 278, 312 at 20 px steps (sheet, read by hand from the second row: 272, 280, 308, 344; main from the second row: 237, 227, 223, 237).
- The page reshapes the collar skin at runtime (`fitNeck`) but not the tank, so the tank follows the skin as drawn (`follow_collar`). Moving it like the other garments let skin poke through the right strap.
- Reproduce on main and on this change: `node tests/body.mjs out.jpg` with `--wear=coat`, `--hide=top,pants,socks,shoes`, or `--clip=walk|wave --at=1.4`; `node tests/render.mjs out.jpg --photo-face` for the split view.

## Feet in socks without sneakers (issue #45)
`sock()` stops at the instep because the sneaker covers the rest, so with the sneakers off her forefoot was missing and the sock's lower half kept the shoe's dark baked shadow.
- `footsock()` in `pipeline/clothes.py` is a second sock, shown only without sneakers (`layers()` in `app/claudia.js`). It has a rounded toe box over the separate toes, a flat sole and its own contact shadows, so `build.sh` now expects 17.
- The sock inside the sneakers and every other built array are byte for byte unchanged.
- Compare: `progress/17-sock-feet.jpg`. Reproduce: `node tests/body.mjs out.jpg --y=.8 --dist=5.8 --hide=shoes` (add `--clip=idle --at=.6` for live Stand).

## Soles above the floor in motion (issue #48)
`pipeline/clips.py` grounds the mocap by its joints, so tilted feet and the sneaker soles sank up to 39 mm (Dance). `plant()` in `app/claudia.js` now finds the lowest skinned point of each foot every frame and bends only that leg until it is on the floor. The foot keeps its angle; the hips, the other foot and the frozen pose don't change. No asset rebuild. Compare: `progress/18-sneaker-floor.jpg`.
- Check: `node tests/ground.mjs` plays every move with sneakers, socks and barefoot, and fails below -1 mm.
- Costs about 0.8 ms a frame (headless Linux). The knee bends up to 17 degrees more in Dance and Walk.
- Still there: both feet are off the floor at times in Dance (up to 38 mm) and Bow (47 mm).

## Face micro-fit (28 December)
`scoring/tune_face.py --apply` moves the face by up to 2 mm toward MediaPipe landmarks on the front portrait and writes `app/face-fit.js` (photoFace mode only, no asset rebuild).
- SFace 0.75 to 0.75. Landmark error: brows 1.2 to 0.9%, mouth 0.7 to 0.6%, jaw 1.1 to 1.3%, overall 0.8 to 0.8%. The change is hard to see.
- Against the traced jaw edge (`measure_lower_face.py`, sheet) it is mixed: chin and lower jaw closer, upper jaw, mouth and chin tip wider (chin tip +5.2 to +10.1%).
- Tried and dropped: a depth pass from MoGe depth maps (`--ref-depth`, `--model-depth`; SFace fell to 0.72), and holding the jaw still or leaving out the mouth (worse).
- Rounds past the second drift. The front face is at about the noise level of the landmarks.
- **Do not merge the micro-fit:** it moves the side view off the sheet's profile portrait. Outline error, sheet px: under chin 0.23 to 0.98, nose tip 0.31 to 0.39, all 0.24 to 0.46 (`scoring/check_profile.py`, camera refitted for `HEAD = .87`; the one in `tuned_profile.json` is stale).
- A second depth fit on face-only 16-bit MoGe maps was dropped too. Moving the nose tip 4 mm changes the map by only 0.6 to 1.2% of face depth (crop noise 0.9%), so the maps mostly read the photo texture, not the shape. The fit moved the nose off the profile (bridge 0.21 to 0.49).

## Neck outline against her sheet (28 December)

- The neck was 12-32 sheet px narrower than the sheet's and sat about 14 px to picture right. `neckSide` in `app/claudia.js` (mirrored in `fit_neck`) now moves each side by rest height, up to 14 mm on picture left. Traced edges are within about 7 px from the jaw to the collar. Sideways only, so the profile is unchanged.
- The dark strip on the side of the neck under the jaw is the hair's shadow, not the texture: it stayed with the albedo replaced by plain skin colour.
- The face micro-fit above was taken out of the app again (it made the profile worse). `scoring/tune_face.py` and the findings stay.

## Chest join and collarbones (28 December)

- The jagged colour edge across the chest was the head mesh cutting through the body. With the photo face, the head's skin now stops at rest height 1.501 and the body carries on. The body mesh ends at about 1.503, so don't raise the cut: a gap opens. `?photoFace=0` is unchanged.
- The body mesh is too coarse to hold collarbones (`shapeClavicle` is off, `CLAVICLE.on: 0`; it had been mostly hidden under the head's skirt). The body material draws them as a height field with a faint warm shade below, placed by rest height from the sheet portrait. `scoring/tune_clavicle.py` still drives the old vertex sculpt and was not rerun.

## Textured skin (28 December)

- With the photo face the default is now what was `?chest=photo`: the head's skin is stitched to the body (`stitchCollar`), her sheet's chest tone is thrown onto it, and `skin-grain.png`, a seamless tile cut from low on that chest, is laid over all skin below the face from three sides in rest space. `scoring/make_chest.py` makes both textures.
- `?chest=stitch` leaves out the textures, `?chest=plain` the stitching too.
- The body mesh already uses all eight WebGPU vertex buffers: a ninth attribute draws a black frame with no error from the test scripts.
- Seen in Dance, and there before: small holes in the tank at the back of the neck and on the straps.

## Outer cheek freckles (28 December)

- The photo face covers only the middle of the face, so the outer cheeks were bare. With the photo face, `M.skin` now speckles them procedurally (0.035 to 0.08 either side, rest height 1.545 to 1.67).

## Skin through the coat's shoulder and collar (issue #49)
In Bow, two bits of shoulder skin came through the coat beside the standing collar. Wave did the same at the back of the collar. Compare: `progress/19-coat-shoulder.jpg`.
- The coat bends there with different bone weights from the skin, so it ends up 2 to 5 mm inside her.
- `app/claudia.js` now also hides skin on the top of her shoulder outside the collar (`shoulder`) while the coat is worn.
- At the back of the collar the coat is 6 mm further out (`nape_` in `pipeline/clothes.py`). Masking didn't work there: it also hid neck skin seen inside the collar, and the head mesh came through too.
- Checked in Bow at 1, 1.9, 2 and 2.1 s, Wave at 0.7, 1.4 and 2.2 s, and Stand. Other moves not checked.

## Neck and shoulders on one surface (issue #51)
Her head and body meshes overlap at the base of the neck with different shapes, normals, shadows and weights: a ragged step, worst with the head turned, over a flat shoulder shelf. No asset rebuild. Compare: `progress/20-neck.jpg`.
- `app/neck.js` moves both, in the rest pose, onto the neck and trapezius of GNM Body (the #52 shape), sampled into `app/neck-target.js` by `pipeline/neck_target.py`. There they share normals, bone weights and contact shadow.
- Only the shape is GNM's. It carries the neck about 4 cm further forward than hers, so it is slid back to her own throat line (`MINE`); her face pixels are unchanged.
- The head mesh sits 1.1 mm inside the body where they overlap. Level with it, it showed in patches. Cutting it off with `alphaTest` left a pinhole at the nape.
- The tank, bra, coat and jacket follow the skin (`joinNeck`); the back of the coat collar is 6 mm further out again.
- The painted head now takes the body's colour below the collar without `?photoFace` too.
- SFace 0.73 to 0.72 and landmark error 0.8% to 1.0% on the sheet camera. The difference is all in the neck and shoulders.
- Still there: the jaw's hard-edged shadow across the neck when her head turns, and peaks at the shoulder corners in a high shrug.
- Check: `node tests/neck.mjs out.jpg` (add `--coat`, `--plain`, `--bare` or `--webgl`).

## Grey blob beside her shoulder (issue #58)
It was not a mesh. The key light cast her own shadow on the studio floor far behind her, and the top of her head's showed past her right shoulder (4.7 m back in the sheet view). The Bust view showed a larger silhouette the same way.
- `app/studio.js` fades her shadow on the backdrop from 1.8 to 3.4 m around where she stands. The shadow at her feet stays; the far end of the long floor shadow is now gone.
- In the sheet view only the blob's pixels changed. Compare: `progress/21-grey-blob.jpg` (photo, before, after; then Bust and Full).

## Head mesh through the collar (issue #60)
Since #51 the head mesh reaches about 10 cm out from the centre at the base of her neck and turns with the neck bone, while the coat over it mostly follows the shoulder. In Bow it stood out through the collar as a wedge. Compare: `progress/22-collar-wedge.jpg`.
- `app/claudia.js` hides the head mesh there while the coat is worn, as it already did the body mesh (`shoulder`), from 8.4 cm out and between 1.44 and 1.52 m.
- Giving the coat the neck's weights instead crumpled the collar and shoulder.
- Checked every move in 147 views with the hair hidden: no new holes.
- Still there: in Bow a small tip of nape crosses the back of the collar (seen at 1.5 s). It was there before.

## Smear on a closing eyelid (issue #62)
With `?photoFace`, the portrait's painted iris, lashes and crease sat on the lids and smeared as a lid slid over the eye. One shared value also averaged both blinks, so a single shut eye got a dark patch. Compare: `progress/23-eyelid-smear.jpg` (blink by smile, before above after), `progress/23-eyelid-smear-hair.jpg`.
- `app/claudia.js` now tracks each eye's blink and swaps that lid to the rig's own skin, fully by blink 0.45. The mask stops below the brows. Lashes and lid shading fade as before, from 0.2.
- With both eyes open the sheet render is byte for byte the same as before.
- Still there: a shut lid is smooth, with no crease, and its lashes are faint.

## Reproducible build (issue #63)
The same inputs gave slightly different bytes in `skin.jpg`, `claudia.bin` and `claudia.json` depending on NumPy/SciPy versions, thread count and CPU instructions.
- `requirements.txt` pins NumPy, SciPy and Pillow. `build.sh` uses one BLAS thread and, on x86-64, the AVX2 code path. Change any of these and rebuild and commit the assets together.
- `pipeline/hair.npz` is no longer tracked; every build makes it.
- Checked on x86-64 Linux only. An Apple Silicon Mac may still differ in the last digits.

## Dark streak on her neck (issue #66)
It was not a mesh or a texture: the ragged tips of her bob cast a hard brown shadow down the side of her neck. Compare: `progress/24-neck-streak.jpg` (photo, before, after; then turned poses before above after).
- Only the fringe's guides cast hair shadow now (`makeHair` in `app/claudia.js`), so her forehead keeps it. The bob no longer shades her cheek, ears, neck, shoulders or the floor.
- Still there, turned or in three-quarter: the jaw's own hard-edged shadow across the neck.

## Specks on the coat edge in Bow (issue #57)
Two causes. Compare: `progress/25-coat-specks.jpg`.
- Dark dots: the coat's stitch line is thinner than a pixel and had a hard edge. It is now smoothed by pixel size (`line()`), like the tank's seams.
- Light dots and the faint skin line: the software renderer, not her. Headless Chrome with no graphics card uses SwiftShader, which lets single pixels of tank or skin from behind the coat win. The same page, pose and camera on Mesa llvmpipe has none (`?webgl`, Chrome flags `--use-angle=gl-egl --ignore-gpu-blocklist`; Bow 1, 1.9, 2 and 2.1 s). No mesh or mask change. Not checked on a real graphics card.
- So check single-pixel specks on llvmpipe or a real card before changing her.
- `tests/body.mjs` draws her 36 mm lower when the shoes are hidden. To isolate a mesh, set the others' `material.visible = false` instead.

## Turned head: jaw shadow and neck specks (issue #68)
With her head 35 degrees to her left, the jaw cast a hard, jagged shadow on her neck, with dotted specks down the far side. Compare: `progress/26-turned-head.jpg` (before, after; front then 35 degrees round).
- The shadow was the key light's shadow map. `app/studio.js` now blurs it over 12 mm within about 13 cm of her throat; elsewhere it is unchanged.
- The specks were the skin's bump on the stretched paint of her neck. It now fades out there, under the jaw.
- Hair tips thin out on the bob too, not just the fringe (`wisp` in `makeHair`).
- Sheet camera: only the hair tips and the jaw's underside changed. SFace 0.72 to 0.71, landmark error 1.0% both (llvmpipe and SwiftShader only, no graphics card).
- Still there: faint vertical streaks under the jaw, from the stretched paint.
- To check single-mesh shadows, turn off the light's `castShadow`; toggling a mesh's did nothing after its first frame.

## Textured skin carried onto the #51 neck (31 December)

- The neck shape is now main's (`app/neck.js`). The 28 December `neckSide` widening, `stitchCollar` and the head-skin cut were dropped, so "Neck outline" and the stitching and cut described above no longer apply.
- Kept: the chest photo tone, the drawn collarbones, `skin-grain.png` on all skin and the outer-cheek freckles. `?chest=plain` leaves out the two textures.
