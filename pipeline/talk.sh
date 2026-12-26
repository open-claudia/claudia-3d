#!/bin/sh
# Make her say a clip's audio:  pipeline/talk.sh clip.mp4 [more audio_talk.py flags, such as --text "..."]
# Leaves renders/talk-claudia.mp4 and renders/talk-side-by-side.mp4 (the clip on the left, her on the right).
set -e
cd "$(dirname "$0")/.."; clip=$1; shift; t=pipeline/t/talk; mkdir -p $t
uv run -q pipeline/audio_talk.py "$clip" --out $t/track.json "$@"
.venv/bin/python pipeline/talk_stage.py "$clip" $t 2>/dev/null
node tests/render_talk.mjs $t/track.json --frames=$t/frames
x264="-c:v libx264 -crf 15 -preset slow -pix_fmt yuv420p -c:a aac -b:a 160k -movflags +faststart"
ffmpeg -v error -y -framerate 24 -i $t/frames/%04d.jpg -i "$clip" -map 0:v -map 1:a -vf "scale=720:720:flags=lanczos" $x264 renders/talk-claudia.mp4
ffmpeg -v error -y -i "$clip" -framerate 24 -i $t/frames/%04d.jpg -filter_complex "[0:v]fps=24,scale=512:512,setsar=1[a];[1:v]scale=512:512:flags=lanczos,setsar=1[b];[a][b]hstack[v]" -map "[v]" -map 0:a $x264 renders/talk-side-by-side.mp4
.venv/bin/python scoring/talk_sync.py "$clip" renders/talk-claudia.mp4 --out $t/sync.json 2>/dev/null
