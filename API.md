# MediaMind AI — REST API (доступ для агентов)

API встроена в то же приложение, что и UI: после запуска
`media_mind_ai.py` (любым из способов — `run.bat`, `run_server.bat`, `--server-only`)
доступна по префиксу **`/api`** на том же порту (по умолчанию 8190;
`run_server - port8191.bat` — 8191).

Swagger UI: `http://127.0.0.1:<порт>/api/docs` · OpenAPI: `/api/openapi.json`

Долгие операции (поиск/кластеризация/файловые операции) выполняются в фоновом
потоке и сразу отдают `task_id`. Статус — `GET /api/tasks/{id}` или `GET /api/status`;
в теле запроса можно передать `wait: true` — эндпоинт подождёт завершения
(не дольше `timeout`) и вернёт результат сразу. Параллельно выполняется одна
тяжёлая задача (иначе 409).

## Дубликаты (вкладка «Дубликаты»)

### `POST /api/dupes/find` — поиск дубликатов
```json
{
  "dirs": ["E:\\папка1", "E:\\папка2"],   // список папок или строка с \n
  "mode": "similar",                        // exact | similar (pHash)
  "threshold": 15,                          // Хэмминг для similar (0-63, больше = шире допуск)
  "video_frames": "3 кадра (0%, 50%, 100%)", // глубина анализа видео (см. /api/options)
  "images": true,
  "videos": false,
  "wait": false,
  "timeout": 900,
  "save_config": false                      // сохранить параметры в config.json
}
```
Ответ: `{task_id, kind, status, progress, ...}`; при `wait: true` — плюс `result`
и `results_page` (первая страница групп).

### `GET /api/dupes/results?page=1&per_page=20&max_files=500&full=false`
Результаты последнего поиска: группы `{name, count, truncated, files[]}`,
у файла `{path, name, hash, size_mb, width, height, mtime, exists}`.

### `POST /api/dupes/apply` — файловые операции над найденным
```json
{
  "action": "copy",            // copy | move | delete (delete — в корзину)
  "dest": "D:\\out",           // обязателен для copy/move; файлы кладутся в dest/<Группа>/
  "mode": "auto",              // auto | all | paths
  "paths": [],                 // для mode=paths
  "groups": ["Group_001"],     // имена/индексы групп, по умолчанию все
  "wait": true,
  "timeout": 600
}
```
`mode=auto` оставляет в группе лучший файл (макс. разрешение, затем размер) —
как «пометить худшие на удаление» в UI; в действие идут остальные.
Ответ: `{status, result: {planned, success, errors, touched_paths}, remaining}`.

## AI сортировка (вкладка «AI Сортировка»)

### `POST /api/cluster/build` — кластеризация
```json
{
  "dirs": ["E:\\папка"],
  "algo": "DBSCAN",            // DBSCAN | K-Means
  "k": 40,                     // число кластеров (K-Means)
  "eps": 0.4,                  // DBSCAN eps (ручной)
  "eps_auto": true,            // авто-подбор eps по k-distance
  "emb_model": null,           // по умолчанию cluster_emb_model из config.json
  "emb_size": 512,
  "batch_size": 16,
  "video_frames": 4,
  "quant_mode": "None",        // None | 8-bit | 4-bit
  "align_domains": true,       // сдвиг векторов видео к векторам картинок
  "images": true,
  "videos": false,
  "wait": false,
  "timeout": 1800,
  "save_config": false
}
```
Файлы, ещё не попавшие в БД, кэшируются на лету (эмбеддинги), остальные берутся
из кэша. Ответ — как у dupes/find.

### `GET /api/cluster/results?page=1&per_page=20&max_files=500&full=false`
Кластеры `{name, count, truncated, files[]}`; имена кластеров — `Cluster_NNN_теги`
или `Outliers_Noise`.

### `POST /api/cluster/apply` — та же схема, что и dupes/apply
Кладёт файлы в `dest/<Имя кластера>/`.

### `POST /api/characters/count` — уникальные персонажи по кадрам
Детекция лиц (InsightFace buffalo_l) в папке с кадрами → эмбеддинги → кластеризация
DBSCAN по косинусной дистанции. Один кластер = один персонаж.
Работает в двух режимах:
- **по готовой папке кадров** (`dir`) — как раньше;
- **по видео + папке проекта** (`video` + `project_dir`) — кадры извлекаются
  сами (этап «кадры»), детекция кэшируется в `project_dir/faces.json` + `faces.npz`.
```json
{
  "dir": "A:\\vid_tmp\\frames",
  "video": "A:\\видео\\фильм.mp4",
  "project_dir": "A:\\видео\\фильм_проект",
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
- `dir` — папка готовых кадров (старый режим).
- `video` + `project_dir` — режим проекта: кадры извлекаются в
  `project_dir/frames` с интервалом `interval` (по умолчанию 1 сек),
  `range_start`/`range_end` — окно обработки в секундах (для часовых фильмов).
- `stride` — детектировать каждый N-й кадр (1 = все; для быстрого просмотра
  часового фильма — 3–5).
- `use_cache` — переиспользовать `faces.json`/`faces.npz` из проекта, если
  отпечаток видео (путь+размер+mtime), интервал, шаг и диапазон совпадают.
  `eps` / `min_samples` / `det_thresh` кэш НЕ сбрасывают — фильтр по уверенности
  применяется на этапе кластеризации, поэтому смена этих параметров мгновенна.
  Повторный запрос тех же параметров — доли секунды (`cache_hit: true`).
- `eps` — порог «тот же человек» (косинусная дистанция). Стандарт InsightFace
  ~0.5–0.64; для тёмных/кровавых/грязных кадров нужно **0.6–0.7**, иначе один
  персонаж дробится на несколько кластеров.
- `min_samples` — минимум лиц в кластере (2 = лицо видно минимум дважды;
  одиночные лица уходят в `noise_faces`).
- `crops_dir` — куда класть лучший образец лица каждого персонажа
  (крупный + резкий + фронтальный; по умолчанию `<проект>/crops` или `<dir>_characters`).
- `Ответ` `characters_result`: `{frames_processed, faces_found, characters,
  noise_faces, eps, min_samples, crops_dir, cache_hit, clusters[]}`; кластер:
  `{id, faces, frames, time_range_sec, first_frames[], all_frames[], best_first[], crop}`
  (`all_frames` — полный список кадров, где встречалось лицо персонажа;
  `best_first` — те же кадры по убыванию сходства к центройду кластера).

### `POST /api/pipeline/frames` — извлечь кадры видео
Извлекает кадры видео в `project_dir/frames` с заданным интервалом.
```json
{
  "video": "A:\\видео\\фильм.mp4",
  "project_dir": "A:\\видео\\фильм_проект",
  "interval": 1.0,
  "range_start": null,
  "range_end": null,
  "force": false,
  "wait": true,
  "timeout": 900
}
```
- `interval` — секунд на кадр (по умолчанию 1.0).
- `range_start`/`range_end` — окно в секундах (для часовых фильмов).
- `force` — перезаписать уже извлечённые кадры (по умолчанию: если кадры есть
  и отпечаток видео/параметры совпадают — пропуск, `skipped: true`).
- Ответ `frames_result`: `{frames_dir, count, skipped}`.
- После успешного извлечения в папке проекта пишется маркер `.project.json`
  (отпечаток видео + параметры) — по нему UI-пайплайн показывает подтверждение
  при смене видео в ту же папку.

### `GET /api/characters/results` — последний запуск подсчёта персонажей (кэш)

### `POST /api/characters/dataset` — датасеты кадров по персонажам
Для каждого выбранного персонажа создаёт подпапку `dest_root/<character_NN>/`
и копирует туда все кадры, где встречалось его лицо (полный `all_frames`
кластера, а не первые 10).
```json
{
  "dir": "A:\\vid_tmp\\frames",
  "video": "A:\\видео\\фильм.mp4",
  "project_dir": "A:\\видео\\фильм_проект",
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
  "dest_root": "A:\\видео\\фильм_проект\\datasets",
  "select_crops": ["A:\\...\\character_04_from_frame_0147.jpg.jpg"],
  "select_ids": null,
  "select_frames": null,
  "select_all": false,
  "do_copy": true,
  "wait": true,
  "timeout": 600
}
```
- Поля проекта (`video`, `project_dir`, `interval`, `range_start/end`, `stride`,
  `use_cache`) — те же, что у `characters/count`: если кэш детекции есть,
  датасеты строятся за доли секунды без повторной детекции.
- `dest_root` — по умолчанию `<проект>/datasets`.
- Выбор персонажа: `select_ids` (1-based ID кластеров), `select_crops` (крапы —
  сопоставление по номеру исходного кадра в имени `from_frame_NNNN`),
  `select_frames` (номера кадров-представителей) или `select_all`.
- `do_copy: false` — dry run: только список того, что будет скопировано.
- `sort_by_similarity: true` (по умолчанию) — кадры датасета сортируются по
  убыванию сходства к центройду кластера: первый файл — самое похожее лицо,
  имена с рангом `0001_frame_NNNN.jpg`, `0002_...` (порядок в проводнике =
  порядок сходства). `false` — старый порядок по номерам кадров без префиксов.
- Ответ `dataset_result`: `{dest_root, copy, eps, total_characters, datasets[]}`;
  датасет: `{label, id, crop, dest, frames, time_range_sec, files[]}`.

### `POST /api/clips/cut` — нарезка клипов по персонажам
Для каждого выбранного персонажа его лица группировруются в непрерывные
отрезки (склейка пробелов ≤ `clip_gap_sec`), каждый отрезок расширяется на
`clip_pad_sec` с каждой стороны и режется из видео через ffmpeg.
```json
{
  "video": "A:\\видео\\фильм.mp4",
  "project_dir": "A:\\видео\\фильм_проект",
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
- `clip_min_sec` — minLength отрезка (короткие выбрасываются); `clip_gap_sec` —
  склеивать пробелы между лицами короче этого порога; `clip_pad_sec` — паддинг
  с каждой стороны; `clip_max` — максимум клипов на персонажа (0 = без лимита).
- `concat: true` — сшить все части персонажа в `<проект>/clips/character_NN/
  character_NN_full.mp4` (concat, без пережатия).
- Имена частей — таймкоды отрезка: `t<старт>-<конец>.mp4` (секунды с нулями,
  например `t0369-0371.mp4`); сортировка по имени = хронология.
- **Продолжение после прерывания:** готовые части (существующий файл с нужным
  именем) не перезаписываются — повторный запуск нарезает только отсутствующие
  и быстро добирает прерванный прогон. Устаревшие части (старое имя `part*.mp4`
  или таймкоды прошлых параметров) удаляются перед нарезкой персонажа.
- **Скорость:** части режутся 3 параллельными процессами ffmpeg,
  `h264_nvenc -cq 20 -preset p2` + `aac 128k` (при отсутствии NVENC —
  `libx264`). 347 клипов часового фильма — ~2 минуты вместо ~10 последовательно.
- Ответ `clips_result`: `{clips_root, video, clips_made, concatenated,
  characters[]}`; элемент: `{id, label, parts, full}`.

### `POST /api/face/search` — поиск по лицу (вкладка «Поиск по лицу»)
Референсное фото с лицом → косинусное сходство эмбеддингов лиц по файлам папок.
Результаты отсортированы по убыванию сходства.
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
- `ref_img` — файл-референс; тесные крапы лица могут не детектиться — лучше
  полное фото с лицом.
- `threshold` — мин. сходство (по умолчанию 0.40, как в UI).
- `videos` — видео сканируются по первому кадру.
- Ответ `face_result`: `{ref_img, dirs, threshold, matches, results[]}`;
  элемент результатов: `{similarity, path}`.

### `GET /api/face/results` — последний поиск по лицу (кэш)

## Обслуживающие эндпоинты

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/api/health` | проверка живости |
| GET | `/api/status` | is_processing, прогресс, активная задача, счётчики результатов |
| GET | `/api/logs?limit=100` | хвост лога |
| GET | `/api/options` | допустимые значения параметров (режимы, модели, кванты, режимы кадров видео) |
| GET | `/api/config` | содержимое config.json |
| POST | `/api/config` | слияние полей в config.json (тело — JSON-объект) |
| GET | `/api/tasks` | список фоновых задач |
| GET | `/api/tasks/{task_id}` | статус задачи (для running — живой прогресс) |
| POST | `/api/tasks/cancel` | отменить активную задачу (тело `{}`) или конкретную `{"task_id": "..."}` |
| GET | `/api/files?dir=...&type=image\|video\|text\|all&limit=5000` | список медиафайлов папки |
| POST | `/api/pipeline/frames` | извлечь кадры видео в папку проекта |
| POST | `/api/characters/count` | уникальные персонажи по кадрам (лица) |
| GET | `/api/characters/results` | последний запуск подсчёта персонажей |
| POST | `/api/characters/dataset` | датасеты кадров по персонажам (копирование) |
| POST | `/api/clips/cut` | нарезка клипов по персонажам (+ склейка full.mp4) |
| POST | `/api/face/search` | поиск по лицу по референс-фото |
| GET | `/api/face/results` | последний поиск по лицу |
| GET | `/media/<полный путь>` | сам файл (существующий роут UI) |
| GET | `/thumb/<полный путь>` | миниатюра 300x300 (кэшируется по хешу контента) |

## Папка проекта (вкладка «Датасеты»)

Один проект = одно видео. Папка проекта — чистый вывод (исходное видео не
копируется и не перемещается):

```
<проект>/
  frames/            # кадры видео (интервал из настроек, по умолчанию 1 сек)
  crops/             # лучший образец каждого персонажа (крупный + резкий + фронтальный)
  faces.json         # кэш детекции: отпечаток видео + метаданные лиц
  faces.npz          # кэш детекции: матрица эмбеддингов
  datasets/          # датасеты кадров по персонажам (character_NN/)
  clips/             # клипы по персонажам (character_NN/t<старт>-<конец>.mp4, _full.mp4)
  .project.json      # маркер: отпечаток видео (путь+размер+mtime) + параметры
```

- **Кэш детекции** — главное для часовых фильмов: повторный запуск тех же
  параметров не пересчитывает лица (доли секунды вместо десятков секунд).
  Ключ — отпечаток видео + интервал + шаг + диапазон + max_frames.
  `eps` / `min_samples` / `det_thresh` кэш НЕ сбрасывают (фильтр det_thresh —
  на этапе кластеризации), смена этих параметров — мгновенная пересборка.
- **Маркер `.project.json`** — пишется после извлечения кадров (UI и API).
  UI-пайплайн сверяет его с выбранным видео: при смене видео в ту же папку
  показывает диалог «Новая папка для этого видео / Очистить и обработать здесь /
  Отмена» — чтобы датасеты и клипы разных видео не перемешались.
- **Этапы — кнопки, не чекбоксы** (UI): на панели «🎞 Кадры» и «🎭 Персонажи»;
  в галерее «📦 Датасеты», «🎬 Нарезать клипы», «🔗 Склеить» — работают по
  отмеченным персонажам. Кэш детекции всегда включён; автосклейки в клипах нет.

## Typical agent workflow

```bash
# 1. Найти дубликаты (картинки+видео, pHash, ждать до 30 мин)
curl -X POST http://127.0.0.1:8190/api/dupes/find -H "Content-Type: application/json" \
     -d '{"dirs":["E:\\архив"],"mode":"similar","threshold":10,"images":true,"videos":true,"wait":true,"timeout":1800}'

# 2. Посмотреть первые группы
curl "http://127.0.0.1:8190/api/dupes/results?per_page=10"

# 3. Оставить лучший файл в каждой группе, остальные скопировать в разбор
curl -X POST http://127.0.0.1:8190/api/dupes/apply -H "Content-Type: application/json" \
     -d '{"action":"copy","dest":"D:\\разбор","mode":"auto"}'

# 4. AI сортировка по смыслу (теги/эмбеддинги)
curl -X POST http://127.0.0.1:8190/api/cluster/build -H "Content-Type: application/json" \
     -d '{"dirs":["E:\\архив"],"algo":"DBSCAN","eps_auto":true,"images":true,"videos":true,"wait":true,"timeout":3600}'

# 5. Результаты сортировки
curl "http://127.0.0.1:8190/api/cluster/results?per_page=20"
```

Примеры на Windows-пути: в JSON обратные слэши экранируются как `\\`,
либо передавайте `dirs` строкой с `\n`-разделителями.

## Реализация (для правки кода)

- Секция «5. REST API» в `media_mind_ai.py` (перед `if __name__`), роуты на том же
  FastAPI-экземпляре NiceGUI (`app`).
- Задачи: `_ApiTask` / `_ApiTaskManager` + рабочие потоки `_api_dupes_worker`,
  `_api_cluster_worker`, `_api_apply_worker` — дёргают те же движки
  (`dupes_engine.find_exact/find_similar`, `cluster_engine.build_clusters`),
  что и кнопки UI, и обновляют то же состояние (`state.dupes_results`,
  `state.cluster_results`, `state.sel_dupes`, `state.sel_cluster`) — UI-галереи
  остаются согласованы, галерея перерисовывается через `_dupes_gallery_ref` /
  `_cluster_gallery_ref`.
- Занятость: `_api_check_busy()` + `api_start_lock` (одна тяжёлая задача;
  `state.is_processing` — общий флаг с UI).
- Отмена: `search_engine.cancel()` (флаг `cancel_flag`) + сброс `is_processing`;
  движки проверяют флаг в своих циклах.
- Swagger-роуты заведены явно (`/api/docs`, `/api/openapi.json`), потому что
  NiceGUI создаёт FastAPI с `docs_url=None`.
