# Claudia, live

A 3D Claudia that moves, talks and changes expression in the browser, built with three.js and WebGPU. Everything she needs is in this folder.

## Start her

Double-click `start.command`, or run `./start.command` and open http://localhost:8173. Press Ctrl+C to stop. It needs Node, or Python 3 if Node isn't installed. Use a current Chrome, Edge or Safari. Opening `app/index.html` directly won't work, because browsers block its files outside a local server.

Add `?webgl` to the address to force the simpler WebGL 2 version, where the hair is styled but not simulated.

The photo overlay on the animated head is on by default; add `?photoFace=0` to see her without it. This mode uses the local reference portrait with a feathered mask around the eyes, mouth and hairline.

## Make her speak

`app/live-talk.html` can say what you type, with her lips moving to it. The speech is AI-generated, made on your computer by [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) on WebGPU, or on WASM where WebGPU fails.

    ./setup-voice.sh path/to/claudia.json    # once; downloads about 440 MB into app/voice/
    ./start.command                          # then open http://localhost:8173/live-talk.html and press Speak

The voice style `claudia.json` isn't published with this project, so without your own copy the page says it is missing. Add `?speech=wasm` to skip WebGPU. The model is under [OpenRAIL-M](https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE), which restricts what you may use it for and requires saying the speech is machine-made.

## Stop her on a frame

The Move card pauses the current move and scrubs through it; the ticks under the slider are named moments (`bow.deepest`). "Copy link to this frame" gives a link that opens paused on the same pose and camera. You can also write one:

    ?pose=bow.deepest&view=back     # a marker, or a held pose: rest, turned, shrug, arms-up
    ?move=bow&t=1.2&view=side       # seconds into a move

Views: `front`, `three-quarter`, `side`, `back`, `over-left-shoulder`, `face`, `bust`, `full`. Poses, markers and views are in `app/poses.js`.

## Let an agent drive her

The same actions are tools (`app/tools.js`): `list_poses`, `set_pose`, `play`, `pause`, `set_view`, `set_outfit`, `set_mood`, `capture_screenshot`.

- **In the browser:** they are offered over WebMCP wherever the browser has it.
- **From another machine:** open the page with `?link=1` and follow [mcp/claudia-3d-mcp](mcp/claudia-3d-mcp/README.md). It connects peer to peer over WebRTC, read-only until you switch on "Let it change her". Both ends need outgoing UDP.

## What still uses the internet

- **Running her:** nothing. three.js 0.180.0 and Trystero 0.27.0 are in `app/vendor/`.
- **The agent link:** off unless you open `?link=1` or switch it on. It then finds your agent through public Nostr relays and STUN servers; the data goes directly between the two, encrypted.
- **Speech:** `./setup-voice.sh` downloads the model and ONNX Runtime once, checking each against a pinned checksum. After that it works offline. The footer's credit link opens claudia.gallery only if you click it. "Speak out loud" uses the browser's own voices, and some of Chrome's voices are online ones; she still mouths the words without them.
- **Rebuilding or scoring her:** `./setup-pipeline.sh` downloads Python packages once. After that both work offline.

## What is here

| Folder | Contents |
|---|---|
| `app/` | The page: `claudia.js` (body, hair, cloth, materials), `neck.js` (neck and shoulders), `studio.js` (lights and cameras), `ui.js` (controls) |
| `mcp/` | The bridge an agent uses to reach the studio's tools |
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
    node tests/frame.mjs && node tests/webmcp.mjs     # frame links, pause and scrub, agent tools
    node tests/link.mjs                               # the P2P link; needs the internet
    .venv/bin/python scoring/score.py renders/new.jpg

`build.sh` replaces the files in `app/assets`, so commit or copy the folder first. With nothing edited, it should leave `git status` clean on x86-64 Linux. If it does not, rerun `./setup-pipeline.sh` to get the pinned versions.

`pipeline/stage1.npz` and `pipeline/hair.npz` are not in Git. `build.sh` makes them, so run that once before `pipeline/clips.py`, `pipeline/hv.py` or `scoring/tune_clothes.py`.

After changing the head, rebuild the experimental overlay from a fresh baseline:

    node tests/render.mjs renders/photo-face-baseline.jpg --plain --face-projection=pipeline/t/photo-face-projection.json
    .venv/bin/python pipeline/photo_face.py renders/photo-face-baseline.jpg pipeline/t/photo-face-projection.json
    node tests/render.mjs renders/photo-face.jpg --photo-face

To refit her side view to the profile portrait on the sheet, then rebuild the overlay again as above:

    .venv/bin/python scoring/tune_profile.py --apply

To refit how far her eye sockets and temples wrap round her head, then build it in:

    .venv/bin/python scoring/tune_midface.py && ./build.sh

To refit her skin tone to the front, three-quarter and side photos together:

    .venv/bin/python scoring/tune_skin.py --apply

## Related projects & resources

### 3D characters & avatars
- **[andrewtdiz/anime-pilot](https://github.com/andrewtdiz/anime-pilot)** ([Clay Engine](https://clayengine.com/) · [@andrew_dizenzo](https://x.com/andrew_dizenzo/status/2136654728155296006) · [@cfenghub](https://x.com/cfenghub/status/2136767129508827569)) — Pure-code procedural 3D anime character built with Three.js, GLSL, and Python from four-view sheets with no external 3D models or image textures (shader-computed animated eyes and `.glb` export).
- **[Digital Avatar Lina](https://lina.9songstudio.com/)** ([@Michaelzsguo](https://x.com/Michaelzsguo/status/2137008355772157997) · [3D graphics breakdown](https://x.com/Michaelzsguo/status/2136301930636861575)) — Real-time WebGL 2 avatar using Gaussian splatting (~238k Gaussians pinned to a 37k-vertex GNM parametric mesh), 383 blendshapes, ray-traced refractive eyes, monocular depth ray-marching backgrounds, IK/motion retargeting, and strand hair physics running client-side at 24 fps.
- **[Diffusion-to-3D extraction](https://x.com/anabology/status/2136708311474995482)** ([@anabology](https://x.com/anabology/status/2136680419378577463)) — Extracting 3D character models directly from diffusion video models into Blender using 3D-scanner-like techniques.
- **[LivePortrait](https://github.com/KlingAIResearch/LivePortrait)** — Portrait animation from a single photo.
- **[UniRig](https://github.com/VAST-AI-Research/UniRig)** — Automatic rigging/skeletons for 3D characters.

### Human motion, pose & animation
*(curated via [@AKhomssi](https://x.com/AKhomssi/status/2136850020859080941))*
- **[Motion Diffusion Model](https://github.com/GuyTevet/motion-diffusion-model)** — Text-to-human-motion diffusion.
- **[HumanML3D](https://github.com/EricGuo5513/HumanML3D)** — 3D human motion-language dataset.
- **[MMPose](https://github.com/open-mmlab/mmpose)** — Open-source pose estimation toolbox.
- **[MediaPipe](https://github.com/google-ai-edge/mediapipe)** — Cross-platform face, hand, and pose tracking.
- **[WHAM](https://github.com/yohanshin/WHAM)** — 3D human motion and reconstruction from monocular video.

### 3D generation, scanning & Blender/agent pipelines
*(curated via [@0xrivvian](https://x.com/0xrivvian/status/2136786739062587523) and [@Gyome1_](https://x.com/Gyome1_/status/2136790247472078857))*
- **Blender & agent skills:** [MCP for Blender](https://github.com/ahujasid/mcp-for-blender), [Blender Skills](https://github.com/EL4CTEO/blender-skills), [Shader Skills](https://github.com/gokayfem/shader-skills), [Blender Anything](https://github.com/TiElixir/blender-anything), [BlenderGIS](https://github.com/domlysz/BlenderGIS), [Molecular Nodes](https://github.com/BradyAJohnston/MolecularNodes)
- **Single-image to 3D:** [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2), [TripoSR](https://github.com/VAST-AI-Research/TripoSR), [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects)
- **Gaussian splatting & scanning:** [Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio), [AHA-3D](https://github.com/KevinXu02/aha-3d), [Spectral](https://github.com/gokayfem/spectral)
- **Worlds, physics, shaders & video:** [Three.js](https://github.com/mrdoob/three.js), [Infinigen](https://github.com/princeton-vl/infinigen), [HunyuanWorld-1.0](https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0), [Cesium](https://github.com/CesiumGS/cesium), [EZ-Tree](https://github.com/dgreenheck/ez-tree), [Jolt Physics](https://github.com/jrouwe/JoltPhysics), [Taichi](https://github.com/taichi-dev/taichi), [OpenVDB](https://github.com/AcademySoftwareFoundation/openvdb), [Material Maker](https://github.com/RodZill4/material-maker), [Silverscreen](https://github.com/gokayfem/silverscreen), [Art Motion](https://github.com/alchaincyf/huashu-art-motion), [ntsc-rs](https://github.com/ntsc-rs/ntsc-rs), [AudioCraft](https://github.com/facebookresearch/audiocraft), [OpenToonz](https://github.com/opentoonz/opentoonz), [HyperFrames](https://github.com/heygen-com/hyperframes)

## Credits

Speech: Supertonic 3 by Supertone (weights OpenRAIL-M, sample code MIT) and ONNX Runtime (MIT). Character: Claudia by anabology, claudia.gallery. A fan work, not affiliated with Anthropic. Face rig: ICT-FaceKit, MIT licence, © 2020 USC Institute for Creative Technologies. Body: MakeHuman, CC0. Motion: mocap.cs.cmu.edu. three.js: MIT. Trystero: MIT. Face models: YuNet and SFace from OpenCV Zoo, and MediaPipe Face Landmarker.
