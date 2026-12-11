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
- `eps` — порог «тот же человек» (косинусная дистанция). Стандарт InsightFace
  ~0.5–0.64; для тёмных/кровавых/грязных кадров нужно **0.6–0.7**, иначе один
  персонаж дробится на несколько кластеров.
- `min_samples` — минимум лиц в кластере (2 = лицо видно минимум дважды;
  одиночные лица уходят в `noise_faces`).
- `crops_dir` — куда класть крап-представителя каждого персонажа
  (по умолчанию `<dir>_characters`).
- `Ответ` `characters_result`: `{frames_processed, faces_found, characters,
  noise_faces, eps, min_samples, crops_dir, clusters[]}`; кластер:
  `{id, faces, frames, time_range_sec, first_frames[], all_frames[], crop}`
  (`all_frames` — полный список кадров, где встречалось лицо персонажа).

### `GET /api/characters/results` — последний запуск подсчёта персонажей (кэш)

### `POST /api/characters/dataset` — датасеты кадров по персонажам
Для каждого выбранного персонажа создаёт подпапку `dest_root/<character_NN>/`
и копирует туда все кадры, где встречалось его лицо (полный `all_frames`
кластера, а не первые 10).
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
- Выбор персонажа: `select_ids` (1-based ID кластеров), `select_crops` (крапы —
  сопоставление по номеру исходного кадра в имени `from_frame_NNNN`),
  `select_frames` (номера кадров-представителей) или `select_all`.
- `do_copy: false` — dry run: только список того, что будет скопировано.
- Ответ `dataset_result`: `{dest_root, copy, eps, total_characters, datasets[]}`;
  датасет: `{label, id, crop, dest, frames, time_range_sec, files[]}`.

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
| POST | `/api/characters/count` | уникальные персонажи по кадрам (лица) |
| GET | `/api/characters/results` | последний запуск подсчёта персонажей |
| POST | `/api/characters/dataset` | датасеты кадров по персонажам (копирование) |
| POST | `/api/face/search` | поиск по лицу по референс-фото |
| GET | `/api/face/results` | последний поиск по лицу |
| GET | `/media/<полный путь>` | сам файл (существующий роут UI) |
| GET | `/thumb/<полный путь>` | миниатюра 300x300 (кэшируется по хешу контента) |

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
