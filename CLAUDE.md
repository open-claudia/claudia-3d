# Claudia 3D

Read `README.md` for how to run and rebuild, and `docs/NOTES.md` for decisions, scores and known gaps before changing how she looks.

- Judge her against the reference photo (`pipeline/crop_front.png`) side by side from the same camera, face first. Look at the render; don't rely on the score alone.
- Show Arsen progress pictures at each visible step.
- Follow Claudia's character notes in `reference/canon.txt`: an adult in her late twenties, no sexualised posing, no logos or text on clothes, one orange streak only.
- After editing `pipeline/`, run `./build.sh`. It stops unless all 13 contact-shadow arrays are built.
- Keep the page offline: `node tests/render.mjs` fails if it requests anything outside this folder.
- Don't put sheen on cloth materials or bump on the tank's edge trim: both drew black specks along edges.
