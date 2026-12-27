# Claudia, live

A 3D Claudia that moves, talks and changes expression in the browser, built with three.js and WebGPU. Everything she needs is in this folder.

## Start her

Double-click `start.command`, or run `./start.command` and open http://localhost:8173. Press Ctrl+C to stop. It needs Node, or Python 3 if Node isn't installed. Use a current Chrome, Edge or Safari. Opening `app/index.html` directly won't work, because browsers block its files outside a local server.

Add `?webgl` to the address to force the simpler WebGL 2 version, where the hair is styled but not simulated.

Add `?photoFace` to try the photo overlay on the animated head. This mode uses the local reference portrait with a feathered mask around the eyes, mouth and hairline.

## What still uses the internet

- **Running her:** nothing. three.js 0.180.0 is in `app/vendor/`. The footer's credit link opens claudia.gallery only if you click it. "Speak out loud" uses the browser's own voices, and some of Chrome's voices are online ones; she still mouths the words without them.
- **Rebuilding or scoring her:** `./setup-pipeline.sh` downloads Python packages once. After that both work offline.

## What is here

| Folder | Contents |
|---|---|
| `app/` | The page: `claudia.js` (body, hair, cloth, materials), `studio.js` (lights and cameras), `ui.js` (controls) |
| `pipeline/` | Scripts and source data that build `app/assets` |
| `scoring/` | Face similarity against the reference photo, with past renders |
| `tests/` | Draws her from the reference photo's camera |
| `reference/` | Claudia's sheets and character notes from claudia.gallery, and the shared Blender video |
| `progress/` | Progress pictures, in order |
| `docs/NOTES.md` | Decisions, scores and known gaps |

## Change her

    ./setup-pipeline.sh                               # once; needs Python 3.11 or newer
    ./build.sh                                        # rebuilds app/assets, about a minute
    node tests/render.mjs renders/new.jpg             # uses your installed Chrome
    .venv/bin/python scoring/score.py renders/new.jpg

`build.sh` replaces the files in `app/assets`, so commit or copy the folder first.

After changing the head, rebuild the experimental overlay from a fresh baseline:

    node tests/render.mjs renders/photo-face-baseline.jpg --face-projection=pipeline/t/photo-face-projection.json
    .venv/bin/python pipeline/photo_face.py renders/photo-face-baseline.jpg pipeline/t/photo-face-projection.json
    node tests/render.mjs renders/photo-face.jpg --photo-face

To refit her side view to the profile portrait on the sheet, then rebuild the overlay again as above:

    .venv/bin/python scoring/tune_profile.py --apply

To refit her skin tone to the front, three-quarter and side photos together:

    .venv/bin/python scoring/tune_skin.py --apply

## Related projects & resources

- **[andrewtdiz/anime-pilot](https://github.com/andrewtdiz/anime-pilot)** ([Clay Engine](https://clayengine.com/) · [@andrew_dizenzo](https://x.com/andrew_dizenzo/status/2136654728155296006) · [@cfenghub](https://x.com/cfenghub/status/2136767129508827569)) — Pure-code procedural 3D anime character built with Three.js, GLSL, and Python from four-view sheets with no external 3D models or image textures (shader-computed animated eyes and `.glb` export).
- **[Digital Avatar Lina](https://lina.9songstudio.com/)** ([@Michaelzsguo](https://x.com/Michaelzsguo/status/2137008355772157997) · [3D graphics breakdown](https://x.com/Michaelzsguo/status/2136301930636861575)) — Real-time WebGL 2 avatar using Gaussian splatting (~238k Gaussians pinned to a 37k-vertex GNM parametric mesh), 383 blendshapes, ray-traced refractive eyes, monocular depth ray-marching backgrounds, IK/motion retargeting, and strand hair physics running client-side at 24 fps.
- **[Diffusion-to-3D extraction](https://x.com/anabology/status/2136708311474995482)** ([@anabology](https://x.com/anabology/status/2136680419378577463)) — Extracting 3D character models directly from diffusion video models into Blender using 3D-scanner-like techniques.
- **Human motion, pose & animation** (via [@AKhomssi](https://x.com/AKhomssi/status/2136850020859080941)):
  - [Motion Diffusion Model](https://github.com/GuyTevet/motion-diffusion-model) — Text-to-human-motion diffusion
  - [HumanML3D](https://github.com/EricGuo5513/HumanML3D) — 3D human motion-language dataset
  - [MMPose](https://github.com/open-mmlab/mmpose) — Open-source pose estimation toolbox
  - [MediaPipe](https://github.com/google-ai-edge/mediapipe) — Cross-platform face, hand, and pose tracking
  - [WHAM](https://github.com/yohanshin/WHAM) — 3D human motion and reconstruction from monocular video

## Credits

Character: Claudia by anabology, claudia.gallery. A fan work, not affiliated with Anthropic. Face rig: ICT-FaceKit, MIT licence, © 2020 USC Institute for Creative Technologies. Body: MakeHuman, CC0. Motion: mocap.cs.cmu.edu. three.js: MIT. Face models: YuNet and SFace from OpenCV Zoo, and MediaPipe Face Landmarker.
