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

### 3.3 Unique characters over frames (faces)

#### `POST /api/characters/count` — count distinct characters in a folder of frames

Detects faces (InsightFace buffalo_l) in every image, clusters the face
embeddings with DBSCAN on cosine distance, and reports one cluster per distinct
character. Ideal for a per-second frame extraction of a video.

```json
{
  "dir": "A:\\vid_tmp\\frames",
  "eps": 0.5,
  "min_samples": 2,
  "det_thresh": 0.5,
  "max_frames": 0,
  "crops_dir": null,
  "wait": true,
  "timeout": 600
}
```

- `dir` — folder of frames/images (non-recursive, sorted).
- `eps` — DBSCAN cosine distance, the «same person» threshold. InsightFace
  standard same-person band is ~0.5–0.64; **dark/bloodied/dirty footage needs
  0.6–0.7** or one character splits into several clusters.
- `min_samples` — minimum faces per cluster to count as a character (2 = a face
  seen at least twice; singletons become noise).
- `det_thresh` — face detection confidence filter (applied on `det_score`).
- `max_frames` — 0 = process all.
- `crops_dir` — where to save one representative face crop per character
  (default `<dir>_characters`).
- Response `characters_result`: `{frames_processed, faces_found, characters,
  noise_faces, eps, min_samples, crops_dir, clusters[]}`; each cluster:
  `{id, faces, frames, time_range_sec, first_frames[], all_frames[], crop}`
  (`all_frames` = every frame where the character's face was detected).

#### `GET /api/characters/results` — last characters run (same payload, cached)

#### `POST /api/characters/dataset` — per-character frame datasets

For each selected character creates `dest_root/<character_NN>/` and copies
every frame where that character's face was detected (full `all_frames`, not
just the first 10).

```json
{
  "dir": "A:\\vid_tmp\\frames",
  "eps": 0.7,
  "min_samples": 2,
  "det_thresh": 0.5,
  "crops_dir": null,
  "dest_root": "A:\\vid_tmp\\datasets",
  "select_crops": ["A:\\vid_tmp\\chars_e0.70\\character_04_from_frame_0147.jpg.jpg"],
  "select_ids": null,
  "select_frames": null,
  "select_all": false,
  "do_copy": true,
  "wait": true,
  "timeout": 600
}
```

- Character selection: `select_ids` (1-based cluster ids), `select_crops`
  (crops — matched by the source frame number in `from_frame_NNNN`),
  `select_frames` (representative frame numbers), or `select_all`.
- `do_copy: false` = dry run: only lists what would be copied.
- Response `dataset_result`: `{dest_root, copy, eps, total_characters,
  datasets[]}`; each dataset: `{label, id, crop, dest, frames,
  time_range_sec, files[]}`.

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
| POST | `/api/characters/count` | count unique characters by face clusters over a frames folder |
| GET | `/api/characters/results` | last characters run payload |
| POST | `/api/characters/dataset` | copy per-character frame datasets into subfolders |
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

### 4.3 Count unique characters in a video (per-second frames)

```bash
# 1. Extract one frame per second into a subfolder
mkdir -p "A:/vid_tmp/frames"
"D:/Programs/Portable/yt-dlp/ffmpeg.exe" -i "A:/vid_tmp/video.mp4" \
     -vf fps=1 -q:v 2 -start_number 1 "A:/vid_tmp/frames/frame_%04d.jpg" -y

# 2. Count distinct characters (raise eps to 0.6-0.7 for dark/bloody footage)
curl -X POST http://127.0.0.1:8190/api/characters/count -H "Content-Type: application/json" \
     -d '{"dir":"A:\\vid_tmp\\frames","eps":0.7,"min_samples":2,"wait":true,"timeout":600}'
```

`characters` in the response = number of distinct characters; `clusters[]` gives
each character's face count, time range and a representative crop for visual
verification. Singletons that match nothing land in `noise_faces`.

### 4.4 Per-character datasets and face search

```bash
# Datasets: one subfolder per character with every frame where they appear
curl -X POST http://127.0.0.1:8190/api/characters/dataset -H "Content-Type: application/json" \
     -d '{"dir":"A:\\vid_tmp\\frames","eps":0.7,"dest_root":"A:\\vid_tmp\\datasets",
          "select_crops":["A:\\vid_tmp\\chars_e0.70\\character_04_from_frame_0147.jpg.jpg"],
          "do_copy":true,"wait":true,"timeout":600}'

# Face search over a folder using a full reference photo
curl -X POST http://127.0.0.1:8190/api/face/search -H "Content-Type: application/json" \
     -d '{"ref_img":"A:\\univer\\ref_face.jpg","dirs":["A:\\comfyui-temp\\output"],
          "threshold":0.40,"wait":true,"timeout":900}'
```

Select characters by crop path (matched on the `from_frame_NNNN` source frame),
by cluster `id`, or `select_all`. Note: two clusters whose representative crop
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
