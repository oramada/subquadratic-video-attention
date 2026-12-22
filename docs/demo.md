# Synchronized video demo

[Download the 60-second MP4](https://github.com/oramada/subquadratic-video-attention/releases/download/v0.2.0/synchronized.mp4)

![Three synchronized clips showing a coastal walk, cherry blossoms and a jellyfish](assets/preview.webp)

The three author-supplied clips play in parallel at their original speed. Each panel is
640 × 384 pixels. The full-resolution H.264 video contains 1,440 frames at 24 fps, with a shared
timer and progress line below the images. The combined preview above samples the same minute at 5 fps.

The [README](../README.md) plays all three scenes as separate, silent 60-second loops.
The animated AVIFs include all 1,440 frames at 24 fps. The WebP fallback uses 8 fps.
The loops can start at slightly different times as the files load. Use the MP4 for
frame-by-frame synchronization and playback controls.

| Time | Frame | What to look for |
| --- | ---: | --- |
| 0 s | 0 | The walker fills the right side of the coastal scene. |
| 20 s | 480 | The lighthouse rises ahead. The mountain is visible through the blossoms. |
| 40 s | 960 | The lighthouse is prominent. The jellyfish drifts above the water. |

The sources also have a frame at exactly 60 seconds, index 1,440. That boundary frame appears
in the manuscript's stills. The synchronized movie plays indices 0 through 1,439.

These clips illustrate long shots. The supplied lighthouse file differs from the archived
experimental render, and the other two clips have no linked run records. The paper's
[reported measurements](../results/README.md) come from separate experimental records.
