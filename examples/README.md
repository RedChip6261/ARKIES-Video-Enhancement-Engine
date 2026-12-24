# Example and test media

All clips come from real ARKIES Animation Studio renders (vertical 9:16, 24 fps, Telugu
production) and from the public ARKIES production files copied into `reference/arkies/`.

| File | Size | Source | Purpose |
|---|---|---|---|
| `source/arkies_nirbala_360p_2s.mp4` | 360x640, 2.0 s, 24 fps, no audio | ARKIES `renders/Nirbala_Opening_60s.mp4` @ 8.0 s, re-encoded CRF 16 | unit tests and quick checks |
| `source/arkies_nirbala_360p_telugu_2s.mp4` | 360x640, 2.0 s, 24 fps, AAC 192 kbps stereo | same render, audio kept | Telugu audio and mux tests |
| `reference/reference_arkies_1080p_2s.mp4` | 1080x1920, 2.0 s, 24 fps, AAC audio | ARKIES `renders/bench/BENCH15_Cinematic_L4.mp4` (native 1080p render) @ 2.0 s, CRF 15 | native 1080p reference for tests 1-4 |
| `subtitles/E001_telugu.srt` | UTF-8 Telugu SRT | `reference/arkies/production/E001.srt` (ARKIES Episode 001) | soft subtitle muxing and slicing test |

`examples/output/` holds the delivered demonstration files produced by AVEE (see
`docs/BENCHMARKS.md` for the exact jobs and measured numbers).
