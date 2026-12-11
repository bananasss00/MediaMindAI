# MediaMind AI (csearch) — REST API Skill

Agent skill for driving the MediaMind AI media organizer
(`M:\csearch\media_mind_ai.py`) through its built-in REST API. The API lives in
the same process as the UI and shares its state: everything the agent does here
is what the user can do in the «Дубликаты» (Dupes) and «AI Сортировка»
(AI Sorting) tabs, and vice versa.

Conventions: this file is the source of truth for the API contract. Code
comments/identifiers/commits are English; user-facing log/UI strings are Russian.

## 1. Starting the server

The API is served by the app itself, on the same port as the UI.

Headless run (recommended for agents):

```bash
cd M:\csearch
.venv/Scripts/python.exe media_mind_ai.py --server-only --host 127.0.0.1 --port 8191
```

Wait for `NiceGUI ready to go on http://127.0.0.1:8191` in stdout, then check:

```bash
curl http://127.0.0.1:8191/api/health
```

- Ports used by the user: `run_server.bat` -> 8190, `run_server - port8191.bat` -> 8191.
  If the user already runs the app (any mode), the API is already live on that port.
- Never run the server in the foreground of your shell tool: start it as a
  background process, test, then kill it when done.
- On Windows kill the listener by PID from `netstat -ano | grep 8191` via
  `powershell Stop-Process -Id <pid> -Force` (git-bash `taskkill //PID` is unreliable here).

## 2. Core model

- Long operations (`find` / `build` / `apply`) run in background threads and
  return `task_id` immediately. Poll `GET /api/tasks/{task_id}` or
  `GET /api/status`, or pass `"wait": true` (+ `"timeout": <seconds>`) in the
  request body to block until done and get the result inline.
- Only ONE heavy task runs at a time (the engines are not parallel-safe).
  A second start attempt returns HTTP 409. The UI's own processing blocks the
  API too — `state.is_processing` is shared between UI and API.
- Cancel: `POST /api/tasks/cancel` — empty body `{}` cancels the active task,
  or `{"task_id": "..."}` for a specific one. Engines check the cancel flag
  inside their loops; cancellation is cooperative.
- Task status values: `queued | running | done | error | cancelled`.
  While `running`, the task dict carries live `progress` and `status_text`.
- **Read-only guarantee:** `find` / `build` / `results` never create, move or
  delete user files and never create group folders on disk. They only write
  internal caches (`image_cache.db`, `dir_cache.json`, `.thumbs/`).
- Group folders on disk (`dest/<Group_name>/...`) are created ONLY by the
  `apply` endpoints, and only when the agent calls them explicitly.
- The API and the UI share `state.dupes_results` / `state.cluster_results` and
  the selection dicts (`sel_dupes` / `sel_cluster`); after API operations the
  open UI galleries re-render automatically.
- Embeddings for clustering are computed on the fly for files not yet cached
  (GPU, ~30 files/s for images) and reused from cache on re-runs. Expect the
  first run on a large folder to dominate the runtime.

## 3. Endpoints

Base URL: `http://127.0.0.1:<port>`. Swagger UI: `/api/docs`, schema: `/api/openapi.json`.

### 3.1 Duplicates (tab «Дубликаты»)

#### `POST /api/dupes/find` — search duplicates

```json
{
  "dirs": ["E:\\папка1", "E:\\папка2"],
  "mode": "similar",
  "threshold": 15,
  "video_frames": "3 кадра (0%, 50%, 100%)",
  "images": true,
  "videos": false,
  "wait": false,
  "timeout": 900,
  "save_config": false
}
```

- `dirs` — list of folders or a single string with `\n` separators.
- `mode`: `exact` (identical content hash) or `similar` (perceptual hash,
  cross-media images+videos). Aliases accepted: `точны`/`точный`/`точное`/`hash`
  and `похожие`/`phash`.
- `threshold` — Hamming distance 0..63 for `similar` (bigger = wider match).
- `video_frames` — video analysis depth; exact strings listed by `GET /api/options`.
- Response: `{task_id, kind, status, progress, params, ...}`. With `wait: true`
  also `result` (`{groups, files, results_url}`) and `results_page` (first page).

#### `GET /api/dupes/results?page=1&per_page=20&max_files=500&full=false`

Last search results. Returns `{groups: [{name, count, truncated, files: [...]}],
total_groups, total_files, page, per_page, pages}`. Each file:
`{path, name, hash, size_mb, width, height, mtime, exists}`.
`full=true` returns every file of every group (can be heavy).

#### `POST /api/dupes/apply` — file operations over found groups

```json
{
  "action": "copy",
  "dest": "D:\\out",
  "mode": "auto",
  "paths": [],
  "groups": ["Group_001"],
  "wait": true,
  "timeout": 600
}
```

- `action`: `copy` | `move` | `delete` (delete goes to the Recycle Bin).
- `dest` — required for copy/move; files land in `dest/<Group_name>/<file>`.
- `mode`: `auto` (keep the best file per group — max resolution then size —
  act on the rest), `all` (every file), `paths` (explicit `paths` list only).
- `groups` — filter by group name or index; default all groups.
- Response `result`: `{action, planned, success, errors, touched_paths}` plus
  `remaining` (groups/files left after move/delete).
- This is the ONLY dupes endpoint that touches the disk.

### 3.2 AI sorting (tab «AI Сортировка»)

#### `POST /api/cluster/build` — cluster by semantic embeddings

```json
{
  "dirs": ["E:\\папка"],
  "algo": "DBSCAN",
  "k": 40,
  "eps": 0.4,
  "eps_auto": true,
  "emb_model": null,
  "emb_size": 512,
  "batch_size": 16,
  "video_frames": 4,
  "quant_mode": "None",
  "align_domains": true,
  "images": true,
  "videos": false,
  "wait": false,
  "timeout": 1800,
  "save_config": false
}
```

- `algo`: `DBSCAN` (density, `eps`/`eps_auto`) or `K-Means` (`k` clusters).
- `eps_auto` — pick eps from the k-distance curve (recommended for DBSCAN).
- `emb_model` — defaults to `cluster_emb_model` from config.json; valid values
  from `GET /api/options` (`embedding_models`).
- `quant_mode`: `None` | `8-bit` | `4-bit`.
- `align_domains` — shift video vectors toward image vectors so photos and
  videos land in the same clusters.
- Response shape identical to dupes/find.

#### `GET /api/cluster/results?page=1&per_page=20&max_files=500&full=false`

Clusters `{name, count, truncated, files: [...]}`; names are
`Cluster_NNN_<tags>` or `Outliers_Noise`. Same pagination params as dupes.

#### `POST /api/cluster/apply` — same schema as dupes/apply

Files land in `dest/<Cluster_name>/`. Same `auto`/`all`/`paths` selection.

### 3.3 Unique characters over frames (faces) + project pipeline

#### `POST /api/pipeline/frames` — extract video frames into a project folder

Extracts frames of a video into `project_dir/frames` at a given interval
(default 1 frame per second). Writes/refreshes the `.project.json` marker.

```json
{
  "video": "A:\\video\\movie.mp4",
  "project_dir": "A:\\video\\movie_project",
  "interval": 1.0,
  "range_start": null,
  "range_end": null,
  "force": false,
  "wait": true,
  "timeout": 900
}
```

- `interval` — seconds per frame (default 1.0).
- `range_start`/`range_end` — processing window in seconds (for hour-long films).
- `force` — re-extract even if frames exist (by default: skip when frames exist
  and the video fingerprint/params match, `skipped: true`).
- Response `frames_result`: `{frames_dir, count, skipped}`.

#### `POST /api/characters/count` — count distinct characters in a folder of frames

Detects faces (InsightFace buffalo_l) in every image, clusters the face
embeddings with DBSCAN on cosine distance, and reports one cluster per distinct
character. Ideal for a per-second frame extraction of a video.
Two modes:
- **frames folder** (`dir`) — as before;
- **video + project folder** (`video` + `project_dir`) — frames are extracted
  on the fly and face detection is cached in `project_dir/faces.json` +
  `faces.npz` (re-runs with the same params are near-instant).

```json
{
  "dir": "A:\\vid_tmp\\frames",
  "video": "A:\\video\\movie.mp4",
  "project_dir": "A:\\video\\movie_project",
  "interval": 1.0,
  "range_start": null,
  "range_end": null,
  "stride": 1,
  "use_cache": true,
  "eps": 0.5,
  "min_samples": 2,
  "det_thresh": 0.7,
  "max_frames": 0,
  "crops_dir": null,
  "wait": true,
  "timeout": 600
}
```

- `dir` — folder of frames/images (non-recursive, sorted).
- `video` + `project_dir` — project mode: frames go to `project_dir/frames`
  at `interval` seconds; `range_start`/`range_end` limit the window.
- `stride` — detect every Nth frame (1 = all; 3–5 for a fast pass over an
  hour-long film).
- `use_cache` — reuse `faces.json`/`faces.npz` when the video fingerprint
  (path+size+mtime), interval, stride and range match (`cache_hit: true` in
  response). `eps` / `min_samples` / `det_thresh` never invalidate the cache —
  the det_thresh filter runs at clustering time, so changing them re-clusters
  from cache in seconds.
- `eps` — DBSCAN cosine distance, the «same person» threshold. InsightFace
  standard same-person band is ~0.5–0.64; **dark/bloodied/dirty footage needs
  0.6–0.7** or one character splits into several clusters.
- `min_samples` — minimum faces per cluster to count as a character (2 = a face
  seen at least twice; singletons become noise).
- `det_thresh` — face detection confidence filter (applied on `det_score` at
  clustering time; changing it does not re-run detection).
- `max_frames` — 0 = process all.
- `crops_dir` — where to save the best-sample face crop per character
  (large + sharp + frontal; default `<project>/crops` or `<dir>_characters`).
- Response `characters_result`: `{frames_processed, faces_found, characters,
  noise_faces, eps, min_samples, crops_dir, cache_hit, clusters[]}`; each cluster:
  `{id, faces, frames, time_range_sec, first_frames[], all_frames[], best_first[], crop}`
  (`all_frames` = every frame where the character's face was detected;
  `best_first` = the same frames ordered by descending similarity to the
  cluster centroid).

#### `GET /api/characters/results` — last characters run (same payload, cached)

#### `POST /api/characters/dataset` — per-character frame datasets

For each selected character creates `dest_root/<character_NN>/` and copies
every frame where that character's face was detected (full `all_frames`, not
just the first 10).

```json
{
  "dir": "A:\\vid_tmp\\frames",
  "video": "A:\\video\\movie.mp4",
  "project_dir": "A:\\video\\movie_project",
  "interval": 1.0,
  "range_start": null,
  "range_end": null,
  "stride": 1,
  "use_cache": true,
  "eps": 0.5,
  "min_samples": 2,
  "det_thresh": 0.7,
  "sort_by_similarity": true,
  "crops_dir": null,
  "dest_root": "A:\\video\\movie_project\\datasets",
  "select_crops": ["A:\\vid_tmp\\chars_e0.70\\character_04_from_frame_0147.jpg.jpg"],
  "select_ids": null,
  "select_frames": null,
  "select_all": false,
  "do_copy": true,
  "wait": true,
  "timeout": 600
}
```

- Project fields (`video`, `project_dir`, `interval`, `range_start/end`,
  `stride`, `use_cache`) — same as `characters/count`: with a detection cache
  the datasets are built in a fraction of a second without re-detection.
- `dest_root` — defaults to `<project>/datasets`.
- Character selection: `select_ids` (1-based cluster ids), `select_crops`
  (crops — matched by the source frame number in `from_frame_NNNN`),
  `select_frames` (representative frame numbers), or `select_all`.
- `do_copy: false` = dry run: only lists what would be copied.
- `sort_by_similarity: true` (default) — dataset frames sorted by descending
  similarity to the cluster centroid: the first file is the most similar face,
  names carry a rank prefix `0001_frame_NNNN.jpg`, `0002_...` so Explorer order
  equals similarity order. `false` — old order by frame numbers, no prefixes.
- Response `dataset_result`: `{dest_root, copy, eps, total_characters,
  datasets[]}`; each dataset: `{label, id, crop, dest, frames,
  time_range_sec, files[]}`.

#### `POST /api/clips/cut` — per-character video clips

For each selected character its face appearances are grouped into continuous
runs (gaps ≤ `clip_gap_sec` are bridged), each run is padded by `clip_pad_sec`
on both sides and cut from the video with ffmpeg.

```json
{
  "video": "A:\\video\\movie.mp4",
  "project_dir": "A:\\video\\movie_project",
  "interval": 1.0,
  "range_start": null,
  "range_end": null,
  "eps": 0.5,
  "min_samples": 2,
  "det_thresh": 0.7,
  "stride": 1,
  "use_cache": true,
  "select_ids": [2, 3],
  "select_crops": null,
  "select_frames": null,
  "select_all": false,
  "clip_min_sec": 0.5,
  "clip_gap_sec": 2.0,
  "clip_pad_sec": 0.3,
  "clip_max": 0,
  "concat": true,
  "wait": true,
  "timeout": 900
}
```

- `clip_min_sec` — minimum run length (shorter runs are dropped);
  `clip_gap_sec` — bridge gaps between appearances; `clip_pad_sec` — padding
  per side; `clip_max` — max clips per character (0 = unlimited).
- `concat: true` — stitch all parts of a character into
  `<project>/clips/character_NN/character_NN_full.mp4` (stream copy, instant).
- Part names carry the segment timecodes: `t<start>-<end>.mp4` (zero-padded
  seconds, e.g. `t0369-0371.mp4`); name order = chronological order.
- **Resume after interrupt:** parts that already exist (same expected name)
  are never re-cut — a re-run only cuts the missing ones and quickly finishes
  an interrupted pass. Stale parts (old `part*.mp4` names or timecodes from
  previous parameters) are deleted before cutting that character.
- **Speed:** parts are cut by 3 parallel ffmpeg processes,
  `h264_nvenc -cq 20 -preset p2` + `aac 128k` (falls back to `libx264` when
  NVENC is missing). 347 clips of an hour-long film: ~2 min vs ~10 min
  sequential.
- Response `clips_result`: `{clips_root, video, clips_made, concatenated,
  characters[]}`; each entry: `{id, label, parts, full}`.

#### `POST /api/crops/cut` — per-character auto-crops (SAM 2.1 point prompts)

For each selected character every frame of its appearance is segmented with
SAM 2.1-tiny (ultralytics): positive point = center of that character's face
bbox in the frame, negative point = center of the largest face bbox assigned
to a DIFFERENT cluster in the same frame (only when such a face exists,
otherwise a single positive point). The crop is taken by MASK extent plus
`pad_ratio` padding, clamped to frame bounds — not by the detection box.

```json
{
  "video": "A:\\video\\movie.mp4",
  "project_dir": "A:\\video\\movie_project",
  "interval": 0.5,
  "range_start": null,
  "range_end": null,
  "stride": 1,
  "use_cache": true,
  "eps": 0.5,
  "min_samples": 2,
  "det_thresh": 0.7,
  "select_ids": [1, 2],
  "select_crops": null,
  "select_frames": null,
  "select_all": false,
  "pad_ratio": 0.05,
  "transparent_bg": false,
  "crops_dir": null,
  "wait": true,
  "timeout": 1200
}
```

- Detection + clustering path is identical to `characters/count` (cached
  `faces.json`/`faces.npz`), so re-runs skip detection entirely.
- `pad_ratio` — padding around the mask extent, fraction of the mask's larger
  side (default 0.05 = 5%).
- `transparent_bg: true` — save RGBA PNG with the SAM mask as alpha channel;
  default false = plain RGB crop.
- `crops_dir` — defaults to `<project>/crops`.
- Output: `<crops_dir>/character_NN/0001_frame_NNNN.png`, `0002_...` — rank
  order = descending similarity to the cluster centroid (same ranking logic as
  the dataset builder).
- **Idempotent:** existing output files are never re-cut; a re-run cuts only
  the missing ones and finishes an interrupted pass (same philosophy as clips).
- Response `crops_result`: `{crops_root, total_characters,
  datasets[]: {label, id, crop, dest, frames, time_range_sec, files[]}}`.
- SAM 2.1-tiny weights auto-download to `weights/sam2.1_t.pt` next to the app
  on first use (~78 MB, resume supported); the loaded model is a per-process
  singleton. `ultralytics` is imported lazily — without it the endpoint fails
  with a clear RuntimeError instead of breaking the app.
- The payload is also shared with the UI as `state.crops_result` (the «Датасеты»
  gallery shows a «кропов: N» counter per character card and a «📂» button to
  open the character's crops folder).

#### `GET /api/crops/results` — last crops run (same payload, cached)

### 3.3b Project folder layout (tab «Датасеты»)

One project = one video. The project folder is pure output (the source video
is never copied or moved):

```
<project>/
  frames/            # video frames (interval from settings, default 1 s)
  crops/             # best sample crop per character (large + sharp + frontal)
  faces.json         # detection cache: video fingerprint + face metadata
  faces.npz          # detection cache: embedding matrix
  datasets/          # per-character frame datasets (character_NN/)
  clips/             # per-character clips (character_NN/t<start>-<end>.mp4, _full.mp4)
  .project.json      # marker: video fingerprint (path+size+mtime) + params
```

- **Detection cache** is the key optimization for hour-long films: re-running
  the same params does not re-compute faces (fractions of a second instead of
  tens of seconds). Key = video fingerprint + interval + stride + range +
  max_frames. `eps` / `min_samples` / `det_thresh` do NOT invalidate the cache —
  the det_thresh filter runs at clustering time, so changing them is instant.
- **`.project.json` marker** is written after frame extraction (UI and API).
  The UI pipeline compares it with the selected video: when the video changes
  for the same folder it asks «Новая папка для этого видео / Очистить и
  обработать здесь / Отмена» so datasets/clips of different videos never mix.
- **Stages are buttons, not checkboxes** (UI): panel «🎞 Кадры» и «🎭 Персонажи»;
  галерея «📦 Датасеты», «🎬 Нарезать клипы», «🔗 Склеить» — работают по
  отмеченным персонажам; в шапке галереи — чекбокс «По сходству»
  (`state.chars_ds_sort_similarity`, по умолчанию включён — кадры датасета
  сортируются по сходству к центройду с ранговыми префиксами). Кэш детекции
  всегда включён; автосклейки в клипах нет.

### 3.4 Face search (tab «Поиск по лицу»)

#### `POST /api/face/search` — find files containing a reference face

Reference photo with a face → cosine similarity of face embeddings over the
given folders; results sorted by similarity descending.

```json
{
  "ref_img": "A:\\univer\\ref_face.jpg",
  "dirs": ["A:\\comfyui-temp\\output"],
  "threshold": 0.40,
  "images": true,
  "videos": false,
  "batch_size": 16,
  "wait": true,
  "timeout": 900
}
```

- `ref_img` — reference file; tight face crops may fail detection — use a
  full photo with the face visible.
- `threshold` — minimum similarity (default 0.40, same as the UI tab).
- `videos` — videos are scanned by their first frame.
- Response `face_result`: `{ref_img, dirs, threshold, matches, results[]}`;
  each result: `{similarity, path}`.

#### `GET /api/face/results` — last face search (same payload, cached)

### 3.5 Supporting endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | liveness check |
| GET | `/api/status` | `is_processing`, progress, active task, dupes/cluster counters |
| GET | `/api/logs?limit=100` | log tail (max 5000) |
| GET | `/api/options` | allowed values: dupes modes, video_frames strings, algos, embedding models, quant modes, extensions, apply actions/modes |
| GET | `/api/config` | full config.json contents |
| POST | `/api/config` | merge fields into config.json (body = JSON object) |
| GET | `/api/tasks` | task history (newest first) |
| GET | `/api/tasks/{task_id}` | one task status (live progress while running) |
| POST | `/api/tasks/cancel` | cancel active task (`{}`) or specific one (`{"task_id": ...}`) |
| GET | `/api/files?dir=...&type=image\|video\|text\|all&limit=5000` | list media files of a folder |
| POST | `/api/pipeline/frames` | extract video frames into a project folder |
| POST | `/api/characters/count` | count unique characters by face clusters over frames |
| GET | `/api/characters/results` | last characters run payload |
| POST | `/api/characters/dataset` | copy per-character frame datasets into subfolders |
| POST | `/api/clips/cut` | cut per-character clips (+ concat full.mp4) |
| POST | `/api/crops/cut` | auto-crop selected characters via SAM 2.1 point prompts |
| GET | `/api/crops/results` | last crops run payload |
| POST | `/api/face/search` | find files matching a reference face |
| GET | `/api/face/results` | last face search payload |
| GET | `/media/<full path>` | the file itself (URL-encoded path) |
| GET | `/thumb/<full path>` | 300x300 thumbnail, cached by content hash |

## 4. Standard workflows

### 4.1 Find duplicates and clean them up

```bash
# 1. Search (images+videos, pHash, block until done, up to 30 min)
curl -X POST http://127.0.0.1:8190/api/dupes/find -H "Content-Type: application/json" \
     -d '{"dirs":["E:\\архив"],"mode":"similar","threshold":10,"images":true,"videos":true,"wait":true,"timeout":1800}'

# 2. Review first groups
curl "http://127.0.0.1:8190/api/dupes/results?per_page=10"

# 3. Keep the best file per group, copy the rest into a review folder
curl -X POST http://127.0.0.1:8190/api/dupes/apply -H "Content-Type: application/json" \
     -d '{"action":"copy","dest":"D:\\разбор","mode":"auto"}'
```

### 4.2 AI sorting into folders

```bash
# 1. Cluster (DBSCAN with auto-eps)
curl -X POST http://127.0.0.1:8190/api/cluster/build -H "Content-Type: application/json" \
     -d '{"dirs":["E:\\архив"],"algo":"DBSCAN","eps_auto":true,"images":true,"videos":true,"wait":true,"timeout":3600}'

# 2. Review clusters
curl "http://127.0.0.1:8190/api/cluster/results?per_page=20"

# 3. Move every file of the two biggest clusters into folders
curl -X POST http://127.0.0.1:8190/api/cluster/apply -H "Content-Type: application/json" \
     -d '{"action":"move","dest":"D:\\сортировка","mode":"all","groups":["Cluster_005","Cluster_001"]}'
```

### 4.3 Count unique characters in a video (project mode)

```bash
# One call does everything: extract frames (1/s) + detect + cluster, cached
curl -X POST http://127.0.0.1:8190/api/characters/count -H "Content-Type: application/json" \
     -d '{"video":"A:\\видео\\фильм.mp4","project_dir":"A:\\видео\\фильм_проект",
          "interval":1.0,"eps":0.5,"min_samples":2,"use_cache":true,"wait":true,"timeout":1800}'

# Re-run with the same params -> cache_hit: true, fractions of a second
```

`characters` in the response = number of distinct characters; `clusters[]` gives
each character's face count, time range and a best-sample crop (large + sharp +
frontal) for visual verification. Singletons that match nothing land in
`noise_faces`.
For an hour-long film add `"stride": 3` (detect every 3rd frame) and/or
`range_start`/`range_end` to limit the window; frames-only extraction is
available via `POST /api/pipeline/frames`.

### 4.4 Per-character datasets, clips and face search

```bash
# Datasets for two specific characters (cached detection -> instant)
curl -X POST http://127.0.0.1:8190/api/characters/dataset -H "Content-Type: application/json" \
     -d '{"video":"A:\\видео\\фильм.mp4","project_dir":"A:\\видео\\фильм_проект",
          "eps":0.5,"select_ids":[2,3],"do_copy":true,"wait":true,"timeout":600}'

# Clips for the same characters, each character stitched into one file
curl -X POST http://127.0.0.1:8190/api/clips/cut -H "Content-Type: application/json" \
     -d '{"video":"A:\\видео\\фильм.mp4","project_dir":"A:\\видео\\фильм_проект",
          "eps":0.5,"select_ids":[2,3],"clip_gap_sec":2.0,"concat":true,"wait":true,"timeout":900}'

# Auto-crops for two characters (SAM 2.1 point prompts, cached detection)
curl -X POST http://127.0.0.1:8190/api/crops/cut -H "Content-Type: application/json" \
     -d '{"video":"A:\\видео\\фильм.mp4","project_dir":"A:\\видео\\фильм_проект",
          "interval":0.5,"eps":0.5,"select_ids":[1,2],"pad_ratio":0.05,
          "wait":true,"timeout":1200}'

# Re-run the identical call -> everything skipped (idempotent), near-instant

# Face search over a folder using a full reference photo
curl -X POST http://127.0.0.1:8190/api/face/search -H "Content-Type: application/json" \
     -d '{"ref_img":"A:\\univer\\ref_face.jpg","dirs":["A:\\comfyui-temp\\output"],
          "threshold":0.40,"wait":true,"timeout":900}'
```

Select characters by crop path (matched on the `from_frame_NNNN` source frame),
by cluster `id`, or `select_all`. Note: two clusters whose best-sample crop
comes from the same frame will both match one crop path — check the response
`datasets[]` and drop extras if you asked for fewer characters.

### 4.5 Python (stdlib only)

```python
import json, time, urllib.request

BASE = "http://127.0.0.1:8191"

def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=3600).read())

def get(path):
    return json.loads(urllib.request.urlopen(BASE + path, timeout=120).read())

task = post("/api/dupes/find", {"dirs": [r"E:\\архив"], "mode": "similar",
                                "threshold": 10, "images": True, "videos": True})
while True:
    st = get(f"/api/tasks/{task['task_id']}")
    if st["status"] not in ("queued", "running"):
        break
    time.sleep(5)
print(st["status"], st.get("result"))
print(get("/api/dupes/results?per_page=5"))
```

## 5. Pitfalls

- **Windows paths in JSON:** escape backslashes (`"E:\\архив"`) or pass dirs as
  one `\n`-joined string. From git-bash, inline `-d '{...}'` gets mangled —
  write the body to a file and use `--data @file`.
- **Long runs are normal:** pHash over ~10k media files took ~14 min; clustering
  with on-the-fly embeddings over ~13k files took ~10 min on an RTX 4080.
  Poll instead of blocking when unsure; `wait: true` respects `timeout` and
  returns a still-`running` task if it expires.
- **409 means busy,** not broken: another task (API or UI) is running. Check
  `GET /api/status`, wait or cancel.
- **Cancel is cooperative:** the task flips to `cancelled` only when the engine
  loop notices the flag (usually within a batch, seconds).
- **`save_config: true`** persists request params into config.json (the same
  keys the UI writes); leave false unless the user wants the tabs pre-filled.
- **apply semantics differ by action:** `copy` leaves results untouched;
  `move`/`delete` remove touched files from results (dupes groups shrink below
  2 files are dropped) — mirrors the UI buttons exactly.
- **Thumbnails/media** for agent-side viewing: `GET /thumb/<urlencoded path>`
  (300x300 jpg) and `GET /media/<urlencoded path>` (original file).
- **Project marker and cache:** frame extraction writes `.project.json`
  (video fingerprint + params). Re-running the same video/interval/stride/range
  reuses `faces.json`/`faces.npz` (`cache_hit: true`); `eps`/`min_samples`/
  `det_thresh` never invalidate the cache (filter runs at clustering time);
  a different video invalidates
  the cache and the frames folder is cleared before re-extraction. One project
  folder = one video — the UI asks for confirmation before mixing videos.
- **Refreshable galleries must stay synchronous:** `characters_gallery_ui`
  has no `await` inside its body; an `await` there lets parallel `refresh()`
  calls interleave and the gallery renders twice in the panel.
- **Crops are idempotent by rank name:** `0001_frame_NNNN.png` names are
  deterministic (similarity rank over `best_first`), so a re-run skips every
  existing file and cuts only what is missing — an interrupted pass is finished,
  never redone.
- **SAM weights:** the first `crops/cut` downloads `sam2.1_t.pt` (~78 MB) into
  `weights/` next to the app (resume supported via a `.part` file); the loaded
  model is a per-process singleton, so the first call pays the load cost once.
- **Do not edit `state`/engine internals from outside the process**; the API is
  the only supported surface. If a capability is missing, extend the
  «5. REST API» section of `media_mind_ai.py` (before `if __name__`).

## 6. Verification checklist (after code changes)

1. `.venv/Scripts/python.exe -m py_compile media_mind_ai.py`
2. Start headless on 8191, `GET /api/health` -> `{"ok": true}`.
3. `GET /api/openapi.json` lists all `/api/*` paths.
4. Small end-to-end: find on a temp folder with known duplicates -> results ->
   apply copy into a temp dest -> verify files on disk -> cancel flow.
5. Kill the server when done.
