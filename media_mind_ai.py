import os

try:
    from dotenv import load_dotenv
    
    env_path = '.env'
    if os.path.exists(env_path):
        for enc in['utf-8', 'cp1251', 'utf-8-sig', 'utf-16']:
            try:
                load_dotenv(dotenv_path=env_path, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
    else:
        load_dotenv()

except ImportError:
    pass

try:
    from send2trash import send2trash
except ImportError:
    print("⚠️ Библиотека send2trash не найдена. Установите: pip install send2trash")
    # Фолбэк на безвозвратное удаление, если библиотеки нет
    send2trash = os.remove

try:
    import imagehash
except ImportError:
    print("⚠️ Библиотека imagehash не найдена. Установите: pip install ImageHash")

try:
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.preprocessing import normalize
    from sklearn.decomposition import PCA
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️ Библиотека scikit-learn не найдена. Установите: pip install scikit-learn")

import argparse
import sys
import asyncio
import inspect
import gc
import time
import json
import math
import shutil
import hashlib
import pickle
import urllib.parse
import io
import sqlite3
import datetime
import concurrent.futures
import threading
import traceback
from collections import defaultdict, deque, OrderedDict
from pathlib import Path
import html as _html
import subprocess
from types import SimpleNamespace

# Внешние библиотеки
import cv2
import av
import numpy as np
import torch

import torch.nn.functional as F

# --- ПРОБРОС SAGE ATTENTION (РУЧНОЙ MONKEY PATCH) ---
# ВАЖНО: SageAttention — приближённое внимание. Для эмбеддинг-моделей оно слегка меняет векторы,
# поэтому патч применяется ТОЛЬКО если пользователь явно включил его в настройках (см. apply_sage_attention).
try:
    from sageattention import sageattn
    SAGEATTENTION_AVAILABLE = True
except Exception as e:
    SAGEATTENTION_AVAILABLE = False
    print(f"⚠️ SageAttention недоступен. Используем стандартный PyTorch SDPA.")
    print(f"   (Детали: {e})")

_original_sdpa = F.scaled_dot_product_attention

def apply_sage_attention():
    """Включает SageAttention (подмена SDPA). Вызывается по настройке 'sage_attention'."""
    if not SAGEATTENTION_AVAILABLE:
        print("⚠️ SageAttention выключен: библиотека не установлена (pip install sageattention).")
        return
    def sage_wrapper(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
        if attn_mask is not None:
            return _original_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kwargs)
        return sageattn(query, key, value, is_causal=is_causal)
    F.scaled_dot_product_attention = sage_wrapper
    print("✅ SageAttention активирован (подменяет SDPA).")

def restore_sdpa():
    """Возвращает стандартный точный SDPA (математически чистые эмбеддинги)."""
    F.scaled_dot_product_attention = _original_sdpa
    print("✅ SageAttention отключен — используется стандартный SDPA.")

# --- ИНТЕГРАЦИЯ INSIGHTFACE ---
try:
    import insightface
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("⚠️ InsightFace недоступен. Для поиска по лицу установите insightface и onnxruntime-gpu.")

from PIL import Image, ImageFile
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer, CrossEncoder, util
from transformers import AutoImageProcessor, AutoModelForImageClassification, SiglipForImageClassification
from nicegui import app, ui, run, context, background_tasks
from nicegui.awaitable_response import AwaitableResponse
from fastapi.responses import FileResponse, Response

# Локальная модель
from aesthetic_predictor_v2_5 import convert_v2_5_from_siglip

ImageFile.LOAD_TRUNCATED_IMAGES = True

current_dir = os.path.dirname(os.path.abspath(__file__))
# Перенаправляем загрузки моделей HF и PyTorch в папку "models"
os.environ["HF_HOME"] = os.path.join(current_dir, "models")
os.environ["TORCH_HOME"] = os.path.join(current_dir, "models")
CONFIG_FILE = os.path.join(current_dir, 'config.json')
THUMB_CACHE_DIR = os.path.join(current_dir, ".thumbs")
os.makedirs(THUMB_CACHE_DIR, exist_ok=True)
# Лимит одновременной генерации миниатюр (см. read_thumb)
thumb_generation_semaphore = threading.Semaphore(8)

SUPPORTED_IMAGES = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff')
SUPPORTED_VIDEOS = ('.mp4', '.avi', '.mov', '.mkv', '.webm')
SUPPORTED_TEXTS  = ('.txt', '.md', '.json', '.csv')
ITEMS_PER_PAGE = 50

# ==========================================
# МОДЕЛИ ЭМБЕДДИНГОВ И NSFW-АДАПТЕРЫ (LoRA)
# ==========================================
# Базовые SFW-модели эмбеддингов:
EMBEDDING_MODELS = [
    'Qwen/Qwen3-VL-Embedding-2B',
    'Qwen/Qwen3-VL-Embedding-8B',
]
# NSFW-версии (дообученные сообществом). Важно: это НЕ полноценные модели,
# а LoRA-адаптеры поверх базовой модели. Поиск NSFW-версии 8B на HuggingFace
# пока ничего не даёт - существует только 2B (Hyphonical/Qwen3-VL-Embedding-2B-NSFW).
NSFW_EMBEDDING_MODELS = [
    'Hyphonical/Qwen3-VL-Embedding-2B-NSFW',
]
# Реестр NSFW-адаптеров: {имя репозитория адаптера: имя репозитория базовой модели}
# Когда на HuggingFace появится NSFW-версия 8B, просто допишите строку:
#   'Hyphonical/Qwen3-VL-Embedding-8B-NSFW': 'Qwen/Qwen3-VL-Embedding-8B',
NSFW_ADAPTER_BASE = {
    'Hyphonical/Qwen3-VL-Embedding-2B-NSFW': 'Qwen/Qwen3-VL-Embedding-2B',
}
# Сводный список для выпадающих списков UI:
ALL_EMBEDDING_MODELS = EMBEDDING_MODELS + NSFW_EMBEDDING_MODELS

# ==========================================
# МЕНЕДЖМЕНТ КОНФИГУРАЦИЙ
# ==========================================
def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception: pass
    return {}

def save_config(updates):
    config = load_config()
    config.update(updates)
    try:
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4)
    except Exception as e:
        print(f"Ошибка сохранения конфига: {e}")

# ==========================================
# FastAPI РОУТИНГ ДЛЯ ПЛЕЕРА И МИНИАТЮР
# ==========================================
@app.get('/media/{file_path:path}')
def read_media(file_path: str):
    clean_path = urllib.parse.unquote(file_path)
    if not os.path.isfile(clean_path):
        # Файл удален/перемещен после индексации: 404 вместо 500,
        # плеер и галереи не должны падать на битых ссылках
        return Response(status_code=404)
    return FileResponse(clean_path)

# ==========================================
# МИНИАТЮРЫ ПО ХЕШУ КОНТЕНТА (ПЕРЕНОСУСТОЙЧИВЫЕ)
# ==========================================
# Миниатюра ключуется ХЕШЕМ СОДЕРЖИМОГО (c_<быстрый_хеш>.jpg), а не md5 пути:
# одинаковые файлы в разных папках (копии/перемещённые) дают ОДНУ миниатюру —
# повторная генерация (декодирование кадра видео) для дубликатов не выполняется.
# Старые миниатюры (32-hex md5 пути) остаются на диске и удаляются кнопкой
# "Удалить старые миниатюры (по-пути)" в настройках.
_THUMB_PREFIX = 'c_'
_thumb_path_hash_lru = OrderedDict()   # path -> content_hash (ограниченный LRU)
_thumb_path_hash_lock = threading.Lock()
_THUMB_PATH_HASH_CAP = 100000

def _resolve_content_hash(clean_path):
    """Хеш содержимого для имени миниатюры: LRU -> БД (files) -> быстрый хеш (~2 МБ чтения).
    Для проиндексированных файлов это мгновенный SELECT, файл не открывается вовсе."""
    with _thumb_path_hash_lock:
        h = _thumb_path_hash_lru.get(clean_path)
        if h is not None:
            try: _thumb_path_hash_lru.move_to_end(clean_path)
            except Exception: pass
            return h
    try:
        h = search_engine.db_cache.get_hash_by_path(clean_path)
    except Exception:
        h = None
    if not h:
        h = get_fast_hash(clean_path)
    with _thumb_path_hash_lock:
        _thumb_path_hash_lru[clean_path] = h
        while len(_thumb_path_hash_lru) > _THUMB_PATH_HASH_CAP:
            _thumb_path_hash_lru.popitem(last=False)
    return h

@app.get('/thumb/{file_path:path}')
def read_thumb(file_path: str):
    clean_path = urllib.parse.unquote(file_path)
    content_hash = _resolve_content_hash(clean_path)
    if content_hash:
        thumb_path = os.path.join(THUMB_CACHE_DIR, f"{_THUMB_PREFIX}{content_hash}.jpg")
    else:
        # Крайний случай (не должно происходить): путь как идентификатор
        thumb_path = os.path.join(THUMB_CACHE_DIR, f"{hashlib.md5(clean_path.encode('utf-8')).hexdigest()}.jpg")

    if os.path.exists(thumb_path):
        # Имя миниатюры детерминировано (хеш контента) — кэшируем в браузере навсегда:
        # повторные рендеры галерей не порождают сетевых запросов
        return FileResponse(thumb_path, headers={'Cache-Control': 'public, max-age=31536000, immutable'})

    ext = os.path.splitext(clean_path)[1].lower()
    try:
        # Ограничиваем одновременную генерацию миниатюр: иначе первый показ большой галереи
        # порождает десятки параллельных открытий полноразмерных файлов и бьет по диску и RAM
        with thumb_generation_semaphore:
            if ext in SUPPORTED_IMAGES:
                with Image.open(clean_path) as img:
                    img.thumbnail((300, 300))
                    img.convert('RGB').save(thumb_path, format="JPEG", quality=80)
            elif ext in SUPPORTED_VIDEOS:
                with av.open(clean_path) as container:
                    stream = container.streams.video[0]
                    frame = None
                    # Берем кадр ~1 сек: первый кадр видео часто черный
                    try:
                        if stream.duration and stream.time_base:
                            dur_s = float(stream.duration * stream.time_base)
                            target_s = min(1.0, dur_s * 0.1)
                            container.seek(int(target_s / float(stream.time_base)), stream=stream, backward=True)
                            for f in container.decode(video=0):
                                frame = f; break
                    except Exception:
                        frame = None
                    if frame is None:
                        for f in container.decode(video=0):
                            frame = f; break
                    if frame is not None:
                        img = frame.to_image()
                        img.thumbnail((300, 300))
                        img.convert('RGB').save(thumb_path, format="JPEG", quality=80)
        if os.path.exists(thumb_path):
            return FileResponse(thumb_path, headers={'Cache-Control': 'public, max-age=31536000, immutable'})
    except: pass
    return Response(status_code=404, headers={'Cache-Control': 'public, max-age=60'})

# ==========================================
# 1. БАЗЫ ДАННЫХ И КЭШ
# ==========================================
def get_fast_hash(file_path):
    """Сверхбыстрое хеширование: Размер + MD5(первый 1 МБ) + MD5(последний 1 МБ)"""
    try:
        size = os.path.getsize(file_path)
        if size == 0:
            return "empty_" + hashlib.md5(file_path.encode('utf-8')).hexdigest()
        
        with open(file_path, 'rb') as f:
            first_mb = f.read(1024 * 1024)
            if size > 1024 * 1024:
                f.seek(max(0, size - 1024 * 1024))
                last_mb = f.read(1024 * 1024)
            else:
                last_mb = b""
        
        h1 = hashlib.md5(first_mb).hexdigest()
        h2 = hashlib.md5(last_mb).hexdigest()
        return f"{size}_{h1}_{h2}"
    except Exception:
        # Fallback если файл заблокирован
        return hashlib.md5(file_path.encode('utf-8')).hexdigest()

# Расширения, для которых важны размеры WxH (текстовые файлы имеют w=h=0 легитимно)
_MEDIA_EXTS = set(SUPPORTED_IMAGES) | set(SUPPORTED_VIDEOS)

# ==========================================
# СЕРИАЛИЗАЦИЯ ЭМБЕДДИНГОВ (СЫРЫЕ БАЙТЫ)
# ==========================================
# Раньше эмбеддинги писались через torch.save(...) на СРЕЗЕ батч-тензора. torch.save сериализует
# весь storage среза целиком (весь батч!), из-за чего каждая строка БД раздувалась до мегабайт.
def encode_features_blob(tensor) -> bytes:
    """Кодирует эмбеддинг: заголовок b'F16:' + float16-байты. В 2 раза компактнее float32
    (база и чтение вдвое меньше), потеря точности косинуса ~0.001 — несущественна."""
    try:
        arr = tensor.detach().cpu().float().contiguous().numpy()
        return b'F16:' + arr.astype(np.float16).tobytes()
    except Exception:
        return b''

def decode_features_blob(blob):
    """Декодирует эмбеддинг из BLOB в np.ndarray (float32, 1-D).
    Обратная совместимость: torch.save-ZIP ('PK'), legacy-pickle (\x80) и сырые float32-байты."""
    if not blob:
        return None
    if blob[:2] == b'PK':
        # Старый раздутый формат torch.save
        t = torch.load(io.BytesIO(blob), weights_only=False)
        return t.float().cpu().numpy().flatten()
    if blob[:1] == b'\x80':
        # Совсем старый pickle-формат
        obj = pickle.loads(blob)
        if isinstance(obj, torch.Tensor): obj = obj.detach().cpu().float().numpy()
        return np.asarray(obj, dtype=np.float32).flatten()
    if blob[:4] == b'F16:':
        # Новый компактный формат: заголовок 4 байта + float16 (в 2 раза меньше float32)
        return np.frombuffer(blob, dtype=np.float16, offset=4).astype(np.float32)
    return np.frombuffer(blob, dtype=np.float32).copy()

def _human_size(n):
    """Человекочитаемый размер для логов пересборки."""
    try: n = float(n)
    except Exception: return '?'
    for unit in ('Б', 'КБ', 'МБ', 'ГБ'):
        if n < 1024 or unit == 'ГБ': return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} ТБ"

def _recode_feature_row(row):
    """(model, hash, blob) -> (model, hash, blob_v2): старый раздутый блоб -> сырые float32-байты.
    Если блоб не декодируется — копируется КАК ЕСТЬ, чтобы пересборка не падала из-за одной битой строки."""
    model, h, blob = row
    try:
        dec = decode_features_blob(blob)
        if dec is not None and dec.size > 0:
            return (model, h, b'F16:' + np.asarray(dec, dtype=np.float16).tobytes())
    except Exception: pass
    return (model, h, blob)

def _recode_face_row(row):
    """(hash, face_idx, blob) -> то же с перекодированием; b''-маркеры 'лиц нет' сохраняются."""
    h, idx, blob = row
    if not blob: return (h, idx, blob)
    try:
        dec = decode_features_blob(blob)
        if dec is not None and dec.size > 0:
            return (h, idx, b'F16:' + np.asarray(dec, dtype=np.float16).tobytes())
    except Exception: pass
    return (h, idx, blob)

# --- КОМПАКЦИЯ ТЕГОВ ---
# Старый код сохранял в tags_cache ВСЕ теги модели с полной точностью float и пробелами в
# JSON (~1 МБ на файл; реальный случай: 41222 строк -> ~47 ГБ). Компактный формат хранит
# только значимые теги, вероятности округлены, JSON без пробелов.
TAGS_KEEP_MIN_PROB = 0.05   # теги с вероятностью ниже — шум для поиска/кластеризации/вывода
TAGS_KEEP_MAX = 800         # максимум тегов на один файл (топ по вероятности)

def _compact_tags_dict(tags_dict):
    """Фильтрует словарь тегов: prob >= TAGS_KEEP_MIN_PROB, максимум TAGS_KEEP_MAX штук,
    вероятности округлены до 3 знаков, порядок — по убыванию вероятности."""
    kept = []
    for k, v in tags_dict.items():
        try: fv = float(v)
        except (TypeError, ValueError): continue
        if fv >= TAGS_KEEP_MIN_PROB: kept.append((str(k), round(fv, 3)))
    kept.sort(key=lambda x: x[1], reverse=True)
    if len(kept) > TAGS_KEEP_MAX: kept = kept[:TAGS_KEEP_MAX]
    return dict(kept)

def _compact_tags_json(tags_dict):
    return json.dumps(_compact_tags_dict(tags_dict), ensure_ascii=False, separators=(',', ':'))

def _compact_tags_row(row):
    """(model, hash, tags_json) -> компактный JSON. Строки <8 КБ (уже компактные) и не-JSON
    копируются как есть — пересборка не падает и повторный вызов идемпотентен."""
    model, h, txt = row
    if not txt or len(txt) < 8192: return (model, h, txt)
    try:
        d = json.loads(txt)
        if not isinstance(d, dict): return (model, h, txt)
        return (model, h, _compact_tags_json(d))
    except Exception:
        return (model, h, txt)

def _sample_avg_row_bytes(c, table, cols, samples=200):
    """Честная оценка среднего размера строки: точечные чтения rowid, размазанные по всей
    таблице (первые N строк могут быть нерепрезентативны — реальный случай: оценка 571 МБ
    по началу tags_cache при фактических ~47 ГБ). 0.0 для пустой/отсутствующей таблицы."""
    try:
        size_expr = '+'.join(f"LENGTH(COALESCE({col},x''))" for col in cols) or '0'
        c.execute(f"SELECT COUNT(*), MIN(rowid), MAX(rowid) FROM {table}")
        row = c.fetchone()
        if not row: return 0.0
        n, lo, hi = row
        if not n or lo is None or hi is None: return 0.0
        if n <= samples:
            c.execute(f"SELECT AVG({size_expr}+40) FROM {table}")
            r = c.fetchone()
            return float(r[0] or 0) if r else 0.0
        step = max(1, (hi - lo) // (samples - 1))
        rowids = list(range(lo, hi + 1, step))[:samples]
        ph = ','.join('?' * len(rowids))
        c.execute(f"SELECT AVG({size_expr}+40) FROM (SELECT {', '.join(cols)} FROM {table} WHERE rowid IN ({ph}))", rowids)
        r = c.fetchone()
        return float(r[0] or 0) if r and r[0] else 0.0
    except Exception:
        return 0.0

# Таблица для векторного popcount по 64-битным значениям (работает на любой версии NumPy)
_POPCNT_LUT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)

def _popcount_u64(values):
    """Число единичных бит в массиве uint64 (векторно, без popcnt-инструкций)."""
    a = np.ascontiguousarray(values, dtype=np.uint64)
    return _POPCNT_LUT[a.view(np.uint8).reshape(-1, 8)].sum(axis=1, dtype=np.int64)

class DatabaseCache:
    # Сколько последних поисковых запросов хранить в sim_cache/rerank_cache_v2 (остальное авто-удаляется)
    SEARCH_HISTORY_KEEP = 30

    def __init__(self, db_path='image_cache.db'):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        # verify_mtime: опциональная проверка "файл не перезаписали по тому же пути"
        # (os.stat по известным путям; при изменении mtime/размера — перехеш).
        # По умолчанию ВЫКЛ (максимальная скорость на HDD/сети), включается в настройках индексатора.
        self.verify_mtime = False
        self._notify = None              # хук для лога дедупликации (назначается из SearchEngine)
        self.last_dedup_stats = {}       # статистика последнего get_or_create_hashes
        self._apply_pragmas()

        self._migrate_if_needed()
        self._init_tables()

        self._compact_done = threading.Event()
        # Фоновая однократная пересборка, если в базе лежат распухшие torch.save-блобы
        threading.Thread(target=self._auto_compact, daemon=True, name='db-auto-compact').start()
        # Фоновая конвертация эмбеддингов в float16: база и чтение ~вдвое компактнее
        threading.Thread(target=self._auto_f16_migrate, daemon=True, name='db-f16-migrate').start()

    def _apply_pragmas(self):
        c = self.conn.cursor()
        c.execute("PRAGMA journal_mode=WAL") 
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute("PRAGMA cache_size=-262144") 
        c.execute("PRAGMA mmap_size=2147483648") 
        c.execute("PRAGMA temp_store=MEMORY")
        c.execute("PRAGMA busy_timeout=30000")

    def _init_tables(self):
        c = self.conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS files (hash TEXT, path TEXT, size_mb REAL, width INTEGER, height INTEGER, mtime REAL, PRIMARY KEY (hash, path))''')
        c.execute('''CREATE TABLE IF NOT EXISTS phash_cache (hash TEXT PRIMARY KEY, phash TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS emb_cache (model TEXT, hash TEXT, features BLOB, PRIMARY KEY (model, hash))''')
        c.execute('''CREATE TABLE IF NOT EXISTS rerank_cache_v2 (model TEXT, query TEXT, hash TEXT, score REAL, ts REAL, PRIMARY KEY (model, query, hash))''')
        c.execute('''CREATE TABLE IF NOT EXISTS aes_cache (model TEXT, hash TEXT, avg_score REAL, max_score REAL, PRIMARY KEY (model, hash))''')
        c.execute('''CREATE TABLE IF NOT EXISTS sim_cache (model TEXT, query TEXT, hash TEXT, score REAL, ts REAL, PRIMARY KEY (model, query, hash))''')
        c.execute('''CREATE TABLE IF NOT EXISTS nsfw_cache (model TEXT, hash TEXT, top_label TEXT, danger_score REAL, details TEXT, PRIMARY KEY (model, hash))''')
        c.execute('''CREATE TABLE IF NOT EXISTS face_cache (hash TEXT, face_idx INTEGER, embedding BLOB, PRIMARY KEY (hash, face_idx))''')
        c.execute('''CREATE TABLE IF NOT EXISTS tags_cache (model TEXT, hash TEXT, tags TEXT, PRIMARY KEY (model, hash))''')
        c.execute('''CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)''')
        
        c.execute('CREATE INDEX IF NOT EXISTS idx_files_path ON files(path)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_nsfw_hash ON nsfw_cache(hash)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_emb_hash ON emb_cache(hash)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_face_hash ON face_cache(hash)')
        c.execute('CREATE INDEX IF NOT EXISTS idx_tags_hash ON tags_cache(hash)')
        # ts-колонки для авто-очистки истории поиска (для баз, созданных до этой версии)
        for t in ('sim_cache', 'rerank_cache_v2'):
            try: c.execute(f"ALTER TABLE {t} ADD COLUMN ts REAL")
            except sqlite3.OperationalError: pass
        # mtime для опциональной проверки замены контента по тому же пути (verify_mtime).
        # Для свежих баз колонка уже есть в CREATE — ALTER молча пропустится.
        try: c.execute("ALTER TABLE files ADD COLUMN mtime REAL")
        except sqlite3.OperationalError: pass
        self.conn.commit()

    def _migrate_if_needed(self):
        c = self.conn.cursor()
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='emb_cache'")
        if c.fetchone():
            c.execute("PRAGMA table_info(emb_cache)")
            cols = [row[1] for row in c.fetchall()]
            if 'path' in cols:
                print("🚀 ВНИМАНИЕ: Найдена старая структура БД! Запускаем авто-миграцию на хеши (ЭТАП 1). Это займет некоторое время...")
                tables_to_migrate =['emb_cache', 'rerank_cache_v2', 'aes_cache', 'sim_cache', 'nsfw_cache', 'face_cache', 'tags_cache']
                for t in tables_to_migrate:
                    try:
                        c.execute(f"ALTER TABLE {t} RENAME TO old_{t}")
                    except Exception: pass
                self.conn.commit()
                self._init_tables()
                self._run_migration()

    def _run_migration(self):
        c = self.conn.cursor()
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'old_%'")
        old_tables = [r[0] for r in c.fetchall()]
        
        unique_paths = set()
        for t in old_tables:
            try:
                c.execute(f"SELECT DISTINCT path FROM {t}")
                for row in c.fetchall(): unique_paths.add(row[0])
            except Exception: pass
        
        print(f"📦 Найдено {len(unique_paths)} уникальных файлов в старом кэше. Хешируем...")
        path_to_hash = {}
        insert_files =[]
        
        for i, p in enumerate(unique_paths):
            if i > 0 and i % 500 == 0: print(f"⏳ Хеширование для миграции: {i}/{len(unique_paths)}")
            if os.path.exists(p):
                h = get_fast_hash(p)
                path_to_hash[p] = h
                try: size_mb = os.path.getsize(p) / (1024*1024)
                except: size_mb = 0.0
                insert_files.append((h, p, size_mb, None, None))
        
        if insert_files:
            c.executemany("INSERT OR IGNORE INTO files (hash, path, size_mb, width, height) VALUES (?, ?, ?, ?, ?)", insert_files)
        
        print("🔄 Перенос данных ИИ в новые таблицы...")
        try:
            c.execute("SELECT model, path, features FROM old_emb_cache")
            c.executemany("INSERT OR IGNORE INTO emb_cache (model, hash, features) VALUES (?, ?, ?)", [(r[0], path_to_hash[r[1]], r[2]) for r in c.fetchall() if r[1] in path_to_hash])
            
            c.execute("SELECT model, path, avg_score, max_score FROM old_aes_cache")
            c.executemany("INSERT OR IGNORE INTO aes_cache (model, hash, avg_score, max_score) VALUES (?, ?, ?, ?)", [(r[0], path_to_hash[r[1]], r[2], r[3]) for r in c.fetchall() if r[1] in path_to_hash])
            
            c.execute("SELECT model, path, top_label, danger_score, details FROM old_nsfw_cache")
            c.executemany("INSERT OR IGNORE INTO nsfw_cache (model, hash, top_label, danger_score, details) VALUES (?, ?, ?, ?, ?)", [(r[0], path_to_hash[r[1]], r[2], r[3], r[4]) for r in c.fetchall() if r[1] in path_to_hash])
            
            c.execute("SELECT path, face_idx, embedding FROM old_face_cache")
            c.executemany("INSERT OR IGNORE INTO face_cache (hash, face_idx, embedding) VALUES (?, ?, ?)", [(path_to_hash[r[0]], r[1], r[2]) for r in c.fetchall() if r[0] in path_to_hash])
            
            c.execute("SELECT model, path, tags FROM old_tags_cache")
            c.executemany("INSERT OR IGNORE INTO tags_cache (model, hash, tags) VALUES (?, ?, ?)",[(r[0], path_to_hash[r[1]], r[2]) for r in c.fetchall() if r[1] in path_to_hash])
        except Exception as e: print(f"⚠️ Ошибка миграции некоторых таблиц: {e}")

        for t in old_tables: c.execute(f"DROP TABLE {t}")
            
        self.conn.commit()
        self.conn.execute("VACUUM")
        print("✅ База данных успешно обновлена до версии с HASH ключами!")

    def get_or_create_hashes(self, paths):
        """Путь -> хеш контента, с созданием записей для новых файлов.
        Дедупликация по хешу (файлы перемещают/копируют — хеш остаётся тем же):
          ЭТАП 0: известные пути берутся из БД (0 обращений к файлу).
                  При verify_mtime=True известные пути дешёво сверяются (os.stat):
                  изменился mtime/размер -> перехеш (защита от замены контента по тому же пути).
          ЭТАП 1: для новых путей считается ТОЛЬКО быстрый хеш (~2 МБ чтения, без открытия декодером).
          ЭТАП 2: пакетный SELECT известных хешей: если содержимое уже встречалось,
                  размеры переиспользуются из БД (0 открытий файла), а исчезнувший
                  старый путь с тем же хешем считается ПЕРЕМЕЩЕНИЕМ (UPDATE пути в БД).
          ЭТАП 3: PIL/PyAV-проба размеров ТОЛЬКО для действительно новых хешей
                  (для видео это чтение заголовка контейнера — самая дорогая часть)."""
        c = self.conn.cursor()
        result = {}
        chunk_size = 900
        verify = bool(getattr(self, 'verify_mtime', False))
        rehash_paths = []
        mtime_adopt = []   # (mtime, hash, path): старые записи без mtime — принимаем текущее состояние

        # --- ЭТАП 0: известные пути из БД (+ опциональная mtime-валидация) ---
        for i in range(0, len(paths), chunk_size):
            chunk = paths[i:i+chunk_size]
            ph = ','.join(['?'] * len(chunk))
            c.execute(f"SELECT path, hash{', mtime' if verify else ''} FROM files WHERE path IN ({ph})", chunk)
            for row in c.fetchall():
                if not verify:
                    result[row[0]] = row[1]
                    continue
                p, h, mt = row[0], row[1], row[2]
                try: st = os.stat(p)
                except OSError: st = None
                if st is None:
                    # Файл сейчас недоступен (сеть/блокировка) — не инвалидировать
                    result[p] = h
                elif mt is None:
                    # Старая запись без mtime: считаем актуальной, запоминаем mtime на будущее
                    mtime_adopt.append((st.st_mtime, h, p))
                    result[p] = h
                else:
                    # Быстрый хеш выглядит как "<size>_<md5>_<md5>" — размер можно сверить даром
                    size_part = h.split('_', 1)[0] if h.count('_') == 2 else None
                    size_ok = (size_part is None) or (size_part.isdigit() and int(size_part) == st.st_size)
                    if size_ok and abs(st.st_mtime - float(mt)) <= 1.0:
                        result[p] = h
                    else:
                        rehash_paths.append(p)

        if rehash_paths:
            # Контент по известному пути изменился: старые записи пути стираются,
            # путь проходит через общий конвейер как новый (с дедупликацией по новому хешу)
            c.executemany("DELETE FROM files WHERE path=?", [(p,) for p in rehash_paths])

        missing = [p for p in paths if p not in result]   # сюда уже входят и rehash-пути (они не попали в result)
        self.last_dedup_stats = {'requested': len(paths), 'db_hits': len(paths) - len(missing),
                                 'hashed': 0, 'dedup_hits': 0, 'probed': 0, 'moves': 0, 'rehashed': len(rehash_paths)}

        insert_data = []
        if missing:
            max_workers = min(16, (os.cpu_count() or 4) * 2)

            # --- ЭТАП 1: быстрый хеш новых путей ПАРАЛЛЕЛЬНО (чистый I/O, декодеры не открываются) ---
            def _hash_only(p):
                if not os.path.exists(p): return None
                try: mt = os.stat(p).st_mtime
                except OSError: mt = None
                return (p, get_fast_hash(p), mt)

            hash_rows = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                for row in executor.map(_hash_only, missing):
                    if row is None: continue
                    result[row[0]] = row[1]
                    hash_rows.append(row)
            self.last_dedup_stats['hashed'] = len(hash_rows)

            # --- ЭТАП 2: что уже известно об этих хешах (копии / перемещения)? ---
            hash_to_rows = {}
            uniq_hashes = list({r[1] for r in hash_rows})
            for i in range(0, len(uniq_hashes), chunk_size):
                chunk = uniq_hashes[i:i + chunk_size]
                ph = ','.join(['?'] * len(chunk))
                c.execute(f"SELECT hash, path, size_mb, width, height FROM files WHERE hash IN ({ph})", chunk)
                for r in c.fetchall():
                    hash_to_rows.setdefault(r[0], []).append((r[1], r[2], r[3], r[4]))

            consumed_stale = set()   # старые пути, уже поглощённые детектом перемещений в этом вызове
            to_probe = []            # (path, hash, mtime) — файлы, чьи размеры неизвестны
            copy_rows = []           # дубликаты: строка создаётся с размерами из уже известной
            for p, h, mt in hash_rows:
                rows = hash_to_rows.get(h)
                if not rows:
                    to_probe.append((p, h, mt))
                    continue

                # Детект перемещения: старый путь с тем же хешем исчез с диска -> UPDATE пути
                moved = False
                for old_path, _s, _w, _hh in rows:
                    if old_path in consumed_stale or old_path == p: continue
                    if not os.path.exists(old_path):
                        # Переносим и mtime нового файла (для будущих verify-проверок)
                        if mt is not None:
                            cur = c.execute("UPDATE files SET path=?, mtime=? WHERE hash=? AND path=?", (p, mt, h, old_path))
                        else:
                            cur = c.execute("UPDATE files SET path=? WHERE hash=? AND path=?", (p, h, old_path))
                        if cur.rowcount and cur.rowcount > 0:
                            consumed_stale.add(old_path)
                            self.last_dedup_stats['moves'] += 1
                            moved = True
                            # Если у переехавшей записи нет размеров для медиа — дозаполним пробой
                            if not (_w or _hh) and os.path.splitext(p)[1].lower() in _MEDIA_EXTS:
                                to_probe.append((p, h, mt))
                            break
                if moved: continue

                # Копия: содержимое уже обработано — переиспользуем размеры, файл НЕ открываем
                best = next((r for r in rows if (r[2] or r[3])), rows[0])
                size_mb, w, hh = best[1], best[2], best[3]
                self.last_dedup_stats['dedup_hits'] += 1
                if (w or hh) or (os.path.splitext(p)[1].lower() not in _MEDIA_EXTS):
                    copy_rows.append((h, p, size_mb, w, hh, mt))
                else:
                    # У существующей записи нет размеров (старая миграция) — дозаполним
                    to_probe.append((p, h, mt))

            # --- ЭТАП 3: проба размеров ТОЛЬКО для новых хешей (PIL/PyAV) ---
            def _probe_dims(p):
                try:
                    size_mb = os.path.getsize(p) / (1024 * 1024)
                    w, h_dim = 0, 0
                    ext = os.path.splitext(p)[1].lower()
                    if ext in SUPPORTED_IMAGES:
                        with Image.open(p) as img:
                            w, h_dim = img.size
                    elif ext in SUPPORTED_VIDEOS:
                        with av.open(p) as container:
                            stream = container.streams.video[0]
                            w, h_dim = stream.width, stream.height
                    return (p, size_mb, w, h_dim)
                except Exception:
                    return (p, 0.0, 0, 0)

            if to_probe:
                self.last_dedup_stats['probed'] = len(to_probe)
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    probed = executor.map(_probe_dims, [t[0] for t in to_probe])
                    for (p, h, mt), (pp, size_mb, w, hh) in zip(to_probe, probed):
                        insert_data.append((h, pp, size_mb, w, hh, mt))

            if copy_rows:
                insert_data.extend(copy_rows)

        if insert_data:
            # Пробы: OR REPLACE (переместившаяся запись могла существовать без размеров);
            # копии: для новых (hash,path) REPLACE ведёт себя как INSERT, при гонке — безопасно
            c.executemany("INSERT OR REPLACE INTO files (hash, path, size_mb, width, height, mtime) VALUES (?, ?, ?, ?, ?, ?)", insert_data)
        if mtime_adopt:
            c.executemany("UPDATE files SET mtime=? WHERE hash=? AND path=?", mtime_adopt)
        if insert_data or mtime_adopt or rehash_paths:
            self.conn.commit()

        # --- Отчёт об экономии (в лог, только если есть что показать) ---
        st = self.last_dedup_stats
        if self._notify is not None and (st['dedup_hits'] or st['moves'] or st['rehashed']):
            parts = [f"♻️ Дедупликация по хешу: файлов: {st['requested']}"]
            if st['db_hits']: parts.append(f"известных по пути: {st['db_hits']}")
            if st['dedup_hits']: parts.append(f"дубликатов контента (открытий файлов избежали): {st['dedup_hits']}")
            if st['moves']: parts.append(f"перемещений (путь обновлён в БД): {st['moves']}")
            if st['rehashed']: parts.append(f"изменившихся перехешировано: {st['rehashed']}")
            try: self._notify(' | '.join(parts))
            except Exception: pass

        return result

    def get_hash_by_path(self, path):
        c = self.conn.cursor()
        c.execute("SELECT hash FROM files WHERE path=?", (path,))
        res = c.fetchone()
        return res[0] if res else None

    # --- Danbooru Tags ---
    def get_tags(self, model_name, file_hash):
        c = self.conn.cursor()
        c.execute("SELECT tags FROM tags_cache WHERE model=? AND hash=?", (model_name, file_hash))
        row = c.fetchone()
        return json.loads(row[0]) if row and row[0] else None

    def save_tags(self, model_name, file_hash, tags_dict):
        c = self.conn.cursor()
        # Компакция при записи (топ-теги, округление, JSON без пробелов) — иначе база
        # снова распухнет: старый код писал весь словарь модели (~1 МБ JSON на файл)
        c.execute("INSERT OR REPLACE INTO tags_cache (model, hash, tags) VALUES (?, ?, ?)", (model_name, file_hash, _compact_tags_json(tags_dict)))
        self.conn.commit()

    def save_tags_batch(self, batch_data):
        if not batch_data: return
        c = self.conn.cursor()
        c.executemany("INSERT OR REPLACE INTO tags_cache (model, hash, tags) VALUES (?, ?, ?)",[(m, h, _compact_tags_json(t)) for m, h, t in batch_data])
        self.conn.commit()

    # --- Face ---
    def get_face_embeddings(self, file_hash):
        c = self.conn.cursor()
        c.execute("SELECT embedding FROM face_cache WHERE hash=?", (file_hash,))
        rows = c.fetchall()
        if not rows: return None
        result = []
        for r in rows:
            if not r[0]: continue
            try:
                dec = decode_features_blob(r[0])
                if dec is not None and dec.size > 0: result.append(dec)
            except Exception: pass
        return result

    def save_face_embeddings_batch(self, batch_data):
        if not batch_data: return
        c = self.conn.cursor()
        insert_data =[]
        for h, embs in batch_data:
            if not embs: 
                insert_data.append((h, -1, b''))
            else:
                for i, emb in enumerate(embs):
                    insert_data.append((h, i, b'F16:' + np.asarray(emb, dtype=np.float16).tobytes()))
        c.executemany("INSERT OR REPLACE INTO face_cache (hash, face_idx, embedding) VALUES (?, ?, ?)", insert_data)
        self.conn.commit()

    # --- NSFW ---
    def get_nsfw_score(self, model_name, file_hash):
        c = self.conn.cursor()
        c.execute("SELECT top_label, danger_score, details FROM nsfw_cache WHERE model=? AND hash=?", (model_name, file_hash))
        return c.fetchone()

    def save_nsfw_score(self, model_name, file_hash, top_label, danger_score, details):
        c = self.conn.cursor()
        c.execute("INSERT OR REPLACE INTO nsfw_cache (model, hash, top_label, danger_score, details) VALUES (?, ?, ?, ?, ?)", (model_name, file_hash, top_label, danger_score, json.dumps(details)))
        self.conn.commit()

    def save_nsfw_scores_batch(self, model_name, items):
        """items: список (file_hash, top_label, danger_score, details_dict). Один commit на батч."""
        if not items: return
        c = self.conn.cursor()
        c.executemany("INSERT OR REPLACE INTO nsfw_cache (model, hash, top_label, danger_score, details) VALUES (?, ?, ?, ?, ?)",
                      [(model_name, h, lbl, d, json.dumps(det)) for h, lbl, d, det in items])
        self.conn.commit()

    # --- Общие ---
    def get_query_sims(self, model_name, query):
        c = self.conn.cursor()
        c.execute("SELECT hash, score FROM sim_cache WHERE model=? AND query=?", (model_name, query))
        return {row[0]: row[1] for row in c.fetchall()}

    def save_query_sims(self, model_name, query, hashes, scores):
        if not hashes: return
        c = self.conn.cursor()
        now = time.time()
        data =[(model_name, query, h, s, now) for h, s in zip(hashes, scores)]
        c.executemany("INSERT OR REPLACE INTO sim_cache (model, query, hash, score, ts) VALUES (?, ?, ?, ?, ?)", data)
        self.conn.commit()
        self._prune_query_caches()

    def get_aesthetic_score(self, model_name, file_hash):
        c = self.conn.cursor()
        c.execute("SELECT avg_score, max_score FROM aes_cache WHERE model=? AND hash=?", (model_name, file_hash))
        return c.fetchone()

    def save_aesthetic_score(self, model_name, file_hash, avg_score, max_score):
        c = self.conn.cursor()
        c.execute("INSERT OR REPLACE INTO aes_cache (model, hash, avg_score, max_score) VALUES (?, ?, ?, ?)", (model_name, file_hash, avg_score, max_score))
        self.conn.commit()

    def save_aesthetic_scores_batch(self, model_name, items):
        """items: список (file_hash, avg_score, max_score). Один commit на батч."""
        if not items: return
        c = self.conn.cursor()
        c.executemany("INSERT OR REPLACE INTO aes_cache (model, hash, avg_score, max_score) VALUES (?, ?, ?, ?)",
                      [(model_name, h, a, m) for h, a, m in items])
        self.conn.commit()

    def get_image_features(self, model_name, file_hash):
        c = self.conn.cursor()
        c.execute("SELECT features FROM emb_cache WHERE model=? AND hash=?", (model_name, file_hash))
        result = c.fetchone()
        if result is not None:
            decoded = decode_features_blob(result[0])
            if decoded is not None:
                return torch.from_numpy(decoded.astype(np.float32, copy=False))
        return None

    def save_image_features(self, model_name, file_hash, features):
        c = self.conn.cursor()
        c.execute("INSERT OR REPLACE INTO emb_cache (model, hash, features) VALUES (?, ?, ?)", (model_name, file_hash, encode_features_blob(features)))
        self.conn.commit()

    def save_image_features_batch(self, model_name, items):
        """Батч-запись эмбеддингов: ОДИН commit на батч вместо fsync на каждый файл.
        items: список (file_hash, tensor)."""
        if not items: return
        c = self.conn.cursor()
        data = [(model_name, h, encode_features_blob(t)) for h, t in items]
        c.executemany("INSERT OR REPLACE INTO emb_cache (model, hash, features) VALUES (?, ?, ?)", data)
        self.conn.commit()

    def get_image_features_batch(self, model_name, hashes):
        """Батч-чтение эмбеддингов: один SQL-запрос на чанк вместо SELECT на файл.
        Возвращает {hash: np.ndarray float32 1-D}."""
        result = {}
        if not hashes: return result
        c = self.conn.cursor()
        uniq = list(set(hashes))
        chunk_size = 900
        for i in range(0, len(uniq), chunk_size):
            chunk = uniq[i:i+chunk_size]
            ph = ','.join(['?'] * len(chunk))
            c.execute(f"SELECT hash, features FROM emb_cache WHERE model=? AND hash IN ({ph})", [model_name] + chunk)
            for h, blob in c.fetchall():
                try:
                    decoded = decode_features_blob(blob)
                    if decoded is not None: result[h] = decoded
                except Exception: pass
        return result

    def get_existing_feature_hashes(self, model_name, hashes):
        """Множество хешей, которые УЖЕ есть в emb_cache (без декодирования блобов) —
        быстрая пакетная проверка кэша: один SELECT на чанк вместо SELECT на файл."""
        result = set()
        if not hashes: return result
        c = self.conn.cursor()
        uniq = list(set(hashes))
        chunk_size = 900
        for i in range(0, len(uniq), chunk_size):
            chunk = uniq[i:i+chunk_size]
            ph = ','.join(['?'] * len(chunk))
            try:
                c.execute(f"SELECT hash FROM emb_cache WHERE model=? AND hash IN ({ph})", [model_name] + chunk)
                for row in c.fetchall(): result.add(row[0])
            except sqlite3.Error: continue
        return result

    def get_tags_batch(self, model_name, hashes):
        """{hash: dict тегов} только для хешей, которые есть в кэше ('{}' = маркер ошибки).
        Хеш отсутствует в результате -> кэша нет, нужен инференс. Один SELECT на чанк."""
        result = {}
        if not hashes: return result
        c = self.conn.cursor()
        uniq = list(set(hashes))
        chunk_size = 900
        for i in range(0, len(uniq), chunk_size):
            chunk = uniq[i:i+chunk_size]
            ph = ','.join(['?'] * len(chunk))
            try:
                c.execute(f"SELECT hash, tags FROM tags_cache WHERE model=? AND hash IN ({ph})", [model_name] + chunk)
            except sqlite3.Error: continue
            for h, txt in c.fetchall():
                try: result[h] = json.loads(txt) if txt else {}
                except Exception: result[h] = {}
        return result

    def get_aesthetic_scores_batch(self, model_name, hashes):
        """{hash: (avg_score, max_score)} по строкам, которые есть в aes_cache."""
        result = {}
        if not hashes: return result
        c = self.conn.cursor()
        uniq = list(set(hashes))
        chunk_size = 900
        for i in range(0, len(uniq), chunk_size):
            chunk = uniq[i:i+chunk_size]
            ph = ','.join(['?'] * len(chunk))
            try:
                c.execute(f"SELECT hash, avg_score, max_score FROM aes_cache WHERE model=? AND hash IN ({ph})", [model_name] + chunk)
            except sqlite3.Error: continue
            for h, a, m in c.fetchall(): result[h] = (a, m)
        return result

    def get_nsfw_scores_batch(self, model_name, hashes):
        """{hash: (top_label, danger_score, details_json)} по строкам, которые есть в nsfw_cache."""
        result = {}
        if not hashes: return result
        c = self.conn.cursor()
        uniq = list(set(hashes))
        chunk_size = 900
        for i in range(0, len(uniq), chunk_size):
            chunk = uniq[i:i+chunk_size]
            ph = ','.join(['?'] * len(chunk))
            try:
                c.execute(f"SELECT hash, top_label, danger_score, details FROM nsfw_cache WHERE model=? AND hash IN ({ph})", [model_name] + chunk)
            except sqlite3.Error: continue
            for row in c.fetchall(): result[row[0]] = (row[1], row[2], row[3])
        return result

    def get_face_embeddings_batch(self, hashes):
        """{hash: [эмбеддинги]} по строкам, которые есть в face_cache ([] = 'лиц нет').
        Хеш отсутствует в результате -> кэша нет, нужен инференс. Один SELECT на чанк."""
        result = {}
        if not hashes: return result
        c = self.conn.cursor()
        uniq = list(set(hashes))
        chunk_size = 900
        for i in range(0, len(uniq), chunk_size):
            chunk = uniq[i:i+chunk_size]
            ph = ','.join(['?'] * len(chunk))
            try:
                c.execute(f"SELECT hash, embedding FROM face_cache WHERE hash IN ({ph})", chunk)
            except sqlite3.Error: continue
            for h, blob in c.fetchall():
                lst = result.setdefault(h, [])
                if not blob: continue
                try:
                    dec = decode_features_blob(blob)
                    if dec is not None and dec.size > 0: lst.append(dec)
                except Exception: pass
        return result

    def get_rerank_scores_batch(self, model_name, query, hashes):
        """{hash: score} по строкам, которые есть в rerank_cache_v2 для данного запроса."""
        result = {}
        if not hashes: return result
        c = self.conn.cursor()
        uniq = list(set(hashes))
        chunk_size = 900
        for i in range(0, len(uniq), chunk_size):
            chunk = uniq[i:i+chunk_size]
            ph = ','.join(['?'] * len(chunk))
            try:
                c.execute(f"SELECT hash, score FROM rerank_cache_v2 WHERE model=? AND query=? AND hash IN ({ph})", [model_name, query] + chunk)
            except sqlite3.Error: continue
            for h, s in c.fetchall(): result[h] = s
        return result

    def _auto_f16_migrate(self):
        """Однократная фоновая конвертация сырых float32-блобов emb_cache/face_cache в формат
        b'F16:' + float16 (вдвое компактнее). decode_features_blob понимает оба формата.
        torch.save('PK')/pickle-блобы пропускаются — ими занимается _auto_compact."""
        self._compact_done.wait()
        time.sleep(2.0)  # дать UI запуститься, чтобы логи не перемешались со стартовыми
        try:
            c = self.conn.cursor()
            c.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            self.conn.commit()
            c.execute("SELECT value FROM meta WHERE key='emb_f16_done'")
            if c.fetchone(): return
            state.add_log("📦 Оптимизация базы: конвертация эмбеддингов в float16 (место ~в 2 раза меньше)...")
            F16 = "x'4631363a'"
            total_done = 0
            # --- emb_cache: один проход по rowid, чанки по 4000 ---
            last_rid = 0
            chunk_no = 0
            while True:
                rd = self.conn.cursor()
                rd.execute(
                    f"SELECT rowid, model, hash, features FROM emb_cache WHERE rowid > ? AND features IS NOT NULL "
                    f"AND length(features)>=4 AND length(features)%4=0 AND substr(features,1,4)<>{F16} "
                    f"AND substr(features,1,2)<>x'504B' AND substr(features,1,1)<>x'80' ORDER BY rowid LIMIT 4000",
                    (last_rid,))
                rows = rd.fetchall()
                if not rows: break
                last_rid = rows[-1][0]
                chunk_no += 1
                ups = []
                for _rid, m, h, blob in rows:
                    try:
                        dec = np.frombuffer(blob, dtype=np.float32)
                        if dec.size: ups.append((b'F16:' + dec.astype(np.float16).tobytes(), m, h))
                    except Exception: pass
                if ups:
                    self.conn.executemany("UPDATE emb_cache SET features=? WHERE model=? AND hash=?", ups)
                    self.conn.commit()
                    total_done += len(ups)
                    if chunk_no == 1 or chunk_no % 10 == 0:
                        state.add_log(f"📦 float16: emb_cache — сконвертировано {total_done} строк...")
            # --- face_cache ---
            last_rid = 0
            while True:
                rd = self.conn.cursor()
                rd.execute(
                    f"SELECT rowid, hash, face_idx, embedding FROM face_cache WHERE rowid > ? AND embedding IS NOT NULL "
                    f"AND length(embedding)>=4 AND length(embedding)%4=0 AND substr(embedding,1,4)<>{F16} "
                    f"AND substr(embedding,1,2)<>x'504B' AND substr(embedding,1,1)<>x'80' ORDER BY rowid LIMIT 4000",
                    (last_rid,))
                rows = rd.fetchall()
                if not rows: break
                last_rid = rows[-1][0]
                ups = []
                for _rid, h, fi, blob in rows:
                    try:
                        dec = np.frombuffer(blob, dtype=np.float32)
                        if dec.size: ups.append((b'F16:' + dec.astype(np.float16).tobytes(), h, fi))
                    except Exception: pass
                if ups:
                    self.conn.executemany("UPDATE face_cache SET embedding=? WHERE hash=? AND face_idx=?", ups)
                    self.conn.commit()
                    total_done += len(ups)
            if total_done:
                state.add_log(f"✅ float16-конвертация завершена: {total_done} строк, база стала примерно вдвое компактнее.")
            else:
                state.add_log("📦 float16: база уже в новом формате, конвертация не требуется.")
            c.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('emb_f16_done', '1')")
            self.conn.commit()
        except Exception as e:
            try: state.add_log(f"⚠️ float16-конвертация прервана: {type(e).__name__}: {e} (продолжится при следующем запуске)")
            except Exception: pass

    def get_rerank_score(self, model_name, query, file_hash):
        c = self.conn.cursor()
        c.execute("SELECT score FROM rerank_cache_v2 WHERE model=? AND query=? AND hash=?", (model_name, query, file_hash))
        result = c.fetchone()
        return result[0] if result is not None else None

    def save_rerank_score(self, model_name, query, file_hash, score):
        c = self.conn.cursor()
        c.execute("INSERT OR REPLACE INTO rerank_cache_v2 (model, query, hash, score, ts) VALUES (?, ?, ?, ?, ?)", (model_name, query, file_hash, score, time.time()))
        self.conn.commit()

    def save_rerank_scores_batch(self, model_name, query, items):
        """items: список (file_hash, score). Один commit на батч."""
        if not items: return
        c = self.conn.cursor()
        now = time.time()
        c.executemany("INSERT OR REPLACE INTO rerank_cache_v2 (model, query, hash, score, ts) VALUES (?, ?, ?, ?, ?)",
                      [(model_name, query, h, s, now) for h, s in items])
        self.conn.commit()
        self._prune_query_caches()

    def get_max_danger_score(self, path):
        h = self.get_hash_by_path(path)
        if not h: return -1.0
        c = self.conn.cursor()
        c.execute("SELECT MAX(danger_score) FROM nsfw_cache WHERE hash=?", (h,))
        res = c.fetchone()
        return res[0] if res and res[0] is not None else -1.0

    def get_max_danger_scores(self, paths):
        """Батч-версия get_max_danger_score: {path: max_danger} за пару SQL-запросов вместо двух на файл."""
        result = {}
        if not paths: return result
        c = self.conn.cursor()
        uniq = list(set(paths))
        chunk_size = 900
        for i in range(0, len(uniq), chunk_size):
            chunk = uniq[i:i+chunk_size]
            ph = ','.join(['?'] * len(chunk))
            c.execute(f"SELECT path, hash FROM files WHERE path IN ({ph})", chunk)
            path_to_hash = {r[0]: r[1] for r in c.fetchall()}
            if not path_to_hash: continue
            hashes = list(path_to_hash.values())
            ph2 = ','.join(['?'] * len(hashes))
            c.execute(f"SELECT hash, MAX(danger_score) FROM nsfw_cache WHERE hash IN ({ph2}) GROUP BY hash", hashes)
            hash_to_danger = {r[0]: r[1] for r in c.fetchall() if r[1] is not None}
            for p, h in path_to_hash.items():
                if h in hash_to_danger: result[p] = hash_to_danger[h]
        return result

    def get_all_models(self):
        c = self.conn.cursor()
        models = set()
        for table in['emb_cache', 'rerank_cache_v2', 'aes_cache', 'sim_cache', 'nsfw_cache']:
            try:
                c.execute(f"SELECT DISTINCT model FROM {table}")
                models.update([r[0] for r in c.fetchall() if r[0]])
            except: pass
        try:
            c.execute("SELECT 1 FROM face_cache LIMIT 1")
            if c.fetchone() is not None: models.add("InsightFace (Лица)")
        except: pass
        return list(models)

    def clear_model_cache(self, model_name=None):
        c = self.conn.cursor()
        tables =['emb_cache', 'rerank_cache_v2', 'aes_cache', 'sim_cache', 'nsfw_cache', 'face_cache', 'tags_cache']
        if model_name:
            if model_name == "InsightFace (Лица)": c.execute("DELETE FROM face_cache")
            else:
                for table in tables:
                    if table == 'face_cache': continue 
                    c.execute(f"DELETE FROM {table} WHERE model=?", (model_name,))
        else:
            for table in tables: c.execute(f"DELETE FROM {table}")
            c.execute("DELETE FROM phash_cache") # Теперь полное удаление сносит и pHash тоже
            c.execute("DELETE FROM files")
        self.conn.commit()
        self.conn.execute("VACUUM")

    def clear_specific_cache(self, cache_type):
        """Точечная очистка конкретных таблиц"""
        c = self.conn.cursor()
        if cache_type == 'phash':
            c.execute("DELETE FROM phash_cache")
        elif cache_type == 'tags':
            c.execute("DELETE FROM tags_cache")
        elif cache_type == 'nsfw_aes':
            c.execute("DELETE FROM nsfw_cache")
            c.execute("DELETE FROM aes_cache")
        elif cache_type == 'search_history':
            c.execute("DELETE FROM sim_cache")
            c.execute("DELETE FROM rerank_cache_v2")
        elif cache_type == 'faces':
            c.execute("DELETE FROM face_cache")
        elif cache_type == 'vacuum':
            self.conn.commit()
            state.add_log("Сжатие базы данных (VACUUM)...")
            self.conn.execute("VACUUM")
            state.add_log("✅ База данных сжата.")
        self.conn.commit()

    def get_all_paths(self):
        c = self.conn.cursor()
        c.execute("SELECT DISTINCT path FROM files")
        return[r[0] for r in c.fetchall() if r[0]]

    def remove_paths(self, paths_to_remove):
        if not paths_to_remove: return
        c = self.conn.cursor()
        chunk_size = 900
        for i in range(0, len(paths_to_remove), chunk_size):
            chunk = paths_to_remove[i:i+chunk_size]
            placeholders = ','.join(['?'] * len(chunk))
            c.execute(f"DELETE FROM files WHERE path IN ({placeholders})", chunk)
        self.conn.commit()

    def purge_orphan_content_caches(self):
        """Удаляет признаки (эмбеддинги/оценки/теги/лица/phash) хешей, которых
        больше нет в files: контент исчез со всех путей (удалён/перемещён с потерей
        кэша путей). Вызывается после remove_paths из кнопки 'Мертвые души'.
        Возвращает {таблица: удалено строк}."""
        c = self.conn.cursor()
        deleted = {}
        for table in ('emb_cache', 'aes_cache', 'nsfw_cache', 'face_cache', 'tags_cache', 'phash_cache'):
            try:
                cur = c.execute(f"DELETE FROM {table} WHERE hash NOT IN (SELECT DISTINCT hash FROM files)")
                deleted[table] = cur.rowcount or 0
            except sqlite3.Error:
                continue
        self.conn.commit()
        return {t: n for t, n in deleted.items() if n}

    def _prune_query_caches(self):
        """Ограничивает рост sim_cache/rerank_cache_v2: хранит только последние SEARCH_HISTORY_KEEP
        поисковых запросов. Каждая строка истории — это оценка на КАЖДЫЙ файл коллекции, поэтому
        без лимита таблицы растут на гигабайты. Сами ИИ-векторы файлов (emb_cache) не трогаются."""
        c = self.conn.cursor()
        for table in ('sim_cache', 'rerank_cache_v2'):
            try:
                c.execute(f"SELECT COUNT(*) FROM (SELECT DISTINCT model, query FROM {table})")
                total = c.fetchone()[0]
                if total <= self.SEARCH_HISTORY_KEEP: continue
                c.execute(f"SELECT model, query FROM {table} GROUP BY model, query ORDER BY MAX(ts) DESC, MAX(rowid) DESC LIMIT -1 OFFSET ?", (self.SEARCH_HISTORY_KEEP,))
                stale = c.fetchall()
                if stale:
                    c.executemany(f"DELETE FROM {table} WHERE model=? AND query=?", stale)
                    self.conn.commit()
                    try: state.add_log(f"🧹 История поиска: удалено {len(stale)} старых запросов из {table} (лимит {self.SEARCH_HISTORY_KEEP}).")
                    except Exception: pass
                    self._maybe_vacuum()
            except sqlite3.Error: pass

    def _maybe_vacuum(self, force=False):
        """VACUUM только когда в файле БД накопилось много свободных страниц (>30%)."""
        try:
            c = self.conn.cursor()
            c.execute("PRAGMA freelist_count"); freelist = c.fetchone()[0]
            c.execute("PRAGMA page_count"); pages = c.fetchone()[0]
            if pages > 0 and (force or freelist / pages > 0.3):
                c.execute("VACUUM")
        except sqlite3.Error: pass

    def _auto_compact(self):
        """Однократная фоновая пересборка 'распухшей' базы.
        Причина распухания: старый код писал эмбеддинги через torch.save на СРЕЗЕ батч-тензора —
        pickle сериализует storage всего батча (мегабайты на строку вместо ~8 КБ). Пересборка
        перезаписывает эмбеддинги и лица сырыми float32-байтами и физически сжимает файл в десятки раз."""
        try:
            cfg = load_config()
            c = self.conn.cursor()
            emb_bloat = False
            if not cfg.get('emb_blob_v2'):
                for probe in ("SELECT 1 FROM emb_cache WHERE substr(features,1,2)=x'504B' LIMIT 1",
                              "SELECT 1 FROM face_cache WHERE substr(embedding,1,2)=x'504B' LIMIT 1"):
                    try:
                        c.execute(probe)
                        if c.fetchone() is not None:
                            emb_bloat = True; break
                    except sqlite3.Error: continue
            # Распухший tags_cache: старый код писал ВСЕ теги модели с полной точностью float
            # (~1 МБ JSON на файл, реальный случай 41к строк -> ~47 ГБ). После компакции строка
            # занимает единицы-десятки КБ, поэтому средняя строка >64 КБ однозначно означает
            # старый формат. Отдельный флаг tags_compact_v3 — чтобы пересборка сработала и
            # тогда, когда emb_blob_v2 уже установлен (база после прошлой пересборки).
            tags_bloat = False
            if not cfg.get('tags_compact_v3'):
                try:
                    c.execute("PRAGMA table_info(tags_cache)")
                    tcols = [r[1] for r in c.fetchall()]
                    if tcols:
                        avg_tags = _sample_avg_row_bytes(c, 'tags_cache', tcols)
                        if avg_tags > 64 * 1024: tags_bloat = True
                except sqlite3.Error: pass
            if not emb_bloat and not tags_bloat:
                save_config({'emb_blob_v2': True, 'tags_compact_v3': True})
                return
            old_size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
            reasons = []
            if emb_bloat: reasons.append("старый формат эмбеддингов")
            if tags_bloat: reasons.append("распухший tags_cache")
            msg = f"🚀 Обнаружена распухшая база ({old_size / (1024**3):.1f} ГБ: {'; '.join(reasons)}). Запущена фоновая пересборка — НЕ запускайте задачи до её завершения."
            print(msg); state.add_log(msg)
            self._rebuild_database()
            save_config({'emb_blob_v2': True, 'tags_compact_v3': True})
            new_size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
            msg = f"✅ Пересборка БД завершена: {old_size / (1024**3):.1f} ГБ -> {new_size / (1024**2):.0f} МБ."
            print(msg); state.add_log(msg)
        except Exception as e:
            detail = f"{type(e).__name__}: {e}"
            print(f"⚠️ Автосжатие БД не удалось: {detail}")
            traceback.print_exc()
            try: state.add_log(f"⚠️ Автосжатие БД не удалось: {detail} (база не тронута, попробуйте перезапуск)")
            except Exception: pass
        finally:
            # f16-конвертация ждёт завершения пересборки, чтобы не писать в заменяемый файл
            self._compact_done.set()

    @staticmethod
    def _remove_db_file(path, label):
        """Удаляет файл БД и его sqlite-сателлиты; при неудаче явно просит удалить вручную."""
        failed = []
        for p in (path, path + '-journal', path + '-wal', path + '-shm'):
            if os.path.exists(p):
                try: os.remove(p)
                except Exception: failed.append(p)
        if failed:
            try: state.add_log(f"⚠️ Не удалось удалить {label} ({', '.join(failed)}) — закройте приложение и удалите эти файлы вручную.")
            except Exception: pass

    def _rebuild_database(self):
        """Строит компактную копию БД в новом файле, проверяет целостность и подменяет старый файл.
        emb_cache и face_cache перекодируются из старых torch.save-блобов в сырые float32-байты;
        tags_cache компактируется (топ-теги вместо всего словаря модели, ~1 МБ -> единицы КБ);
        битая строка копируется как есть (число строк сохраняется, пересборка не прерывается).
        sim_cache/rerank_cache_v2 переносятся пустыми (история поиска пересчитается автоматически)."""
        new_path = self.db_path + '.new'
        bak_path = self.db_path + '.bak'
        # Убираем недоделки прошлых запусков; если файл залочен системой — сразу ясная инструкция
        for p in (new_path, new_path + '-journal', new_path + '-wal', new_path + '-shm'):
            if os.path.exists(p):
                try: os.remove(p)
                except Exception as e:
                    raise Exception(f"занят файл {p} ({e}); закройте приложение, удалите его вручную и запустите снова")

        conn = self.conn
        c = conn.cursor()
        rd = conn.cursor()  # ОТДЕЛЬНЫЙ курсор чтения: раньше SELECT и executemany делили один курсор,
                            # и executemany сбрасывал SELECT — цикл останавливался после первого чанка
        c.execute("ATTACH DATABASE ? AS compact", (new_path,))
        try:
            # Новый файл одноразовый: журнал не нужен, скорость записи максимальная.
            # Если процесс оборвётся — недоделанный .new удалится при следующем запуске,
            # старая база не трогается до успешной финальной подмены.
            for pragma in ("PRAGMA compact.journal_mode=OFF", "PRAGMA compact.synchronous=OFF", "PRAGMA compact.page_size=8192"):
                try: c.execute(pragma)
                except sqlite3.Error: pass

            for ddl in (
                'CREATE TABLE compact.files (hash TEXT, path TEXT, size_mb REAL, width INTEGER, height INTEGER, mtime REAL, PRIMARY KEY (hash, path))',
                'CREATE TABLE compact.phash_cache (hash TEXT PRIMARY KEY, phash TEXT)',
                'CREATE TABLE compact.emb_cache (model TEXT, hash TEXT, features BLOB, PRIMARY KEY (model, hash))',
                'CREATE TABLE compact.rerank_cache_v2 (model TEXT, query TEXT, hash TEXT, score REAL, ts REAL, PRIMARY KEY (model, query, hash))',
                'CREATE TABLE compact.aes_cache (model TEXT, hash TEXT, avg_score REAL, max_score REAL, PRIMARY KEY (model, hash))',
                'CREATE TABLE compact.sim_cache (model TEXT, query TEXT, hash TEXT, score REAL, ts REAL, PRIMARY KEY (model, query, hash))',
                'CREATE TABLE compact.nsfw_cache (model TEXT, hash TEXT, top_label TEXT, danger_score REAL, details TEXT, PRIMARY KEY (model, hash))',
                'CREATE TABLE compact.face_cache (hash TEXT, face_idx INTEGER, embedding BLOB, PRIMARY KEY (hash, face_idx))',
                'CREATE TABLE compact.tags_cache (model TEXT, hash TEXT, tags TEXT, PRIMARY KEY (model, hash))',
            ):
                c.execute(ddl)
            conn.commit()

            # Сводка по размерам: сразу видно, какая таблица съедает гигабайты.
            # Средний размер строки — точечная выборка по rowid со ВСЕЙ таблицы: первые 500
            # строк лгут (tags_cache показывал 571 МБ при реальных ~47 ГБ). Пустые таблицы
            # ПРОПУСКАЕМ: раньше c.fetchone()[0] на пустой rerank_cache_v2 ронял ВСЮ
            # пересборку ('NoneType' object is not subscriptable).
            for t in ('emb_cache', 'face_cache', 'sim_cache', 'rerank_cache_v2', 'files', 'phash_cache', 'aes_cache', 'nsfw_cache', 'tags_cache'):
                try:
                    c.execute(f"PRAGMA table_info({t})")
                    cols = [r[1] for r in c.fetchall()]
                    if not cols: continue
                    c.execute(f"SELECT COUNT(*) FROM {t}")
                    n = c.fetchone()[0] or 0
                    if not n: continue
                    avg = _sample_avg_row_bytes(c, t, cols)
                    if avg:
                        msg = f"   • {t}: {n} строк, ~{_human_size(avg * n)} всего (оценка)"
                        print(msg); state.add_log(msg)
                except Exception: pass

            # Малые таблицы копируем как есть (по одной — чтобы в логе было видно, где задержка).
            # tags_cache сюда НЕ входит: он переносится ниже с компакцией (случай ~47 ГБ старых тегов).
            for t in ('files', 'phash_cache', 'aes_cache', 'nsfw_cache'):
                c.execute(f"INSERT INTO compact.{t} SELECT * FROM {t}")
                conn.commit()

            # face_cache и emb_cache — с перекодированием блобов в сырые байты.
            # Чтение — keyset-пагинацией по rowid отдельным курсором, декод — в пуле потоков.
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                for t, cols, chunk, recode, label in (
                    # face_cache: маленький чанк — старые блобы лиц могут весить МБ каждая
                    # (тот же баг storage-среза батча), большой чанк = гигабайты RAM
                    ('face_cache', 'hash, face_idx, embedding', 200, _recode_face_row, 'лица'),
                    # tags_cache: маленький чанк — старые JSON-теги весят ~1 МБ на строку,
                    # а распарсенный dict занимает в RAM в 2-3 раза больше текста
                    ('tags_cache', 'model, hash, tags', 100, _compact_tags_row, 'теги'),
                    ('emb_cache', 'model, hash, features', 500, _recode_feature_row, 'эмбеддинги'),
                ):
                    c.execute(f"SELECT COUNT(*) FROM {t}")
                    total = c.fetchone()[0]
                    if not total: continue
                    done, last_rowid, t0, last_log = 0, 0, time.time(), 0.0
                    while True:
                        rows = rd.execute(f"SELECT rowid, {cols} FROM {t} WHERE rowid > ? ORDER BY rowid LIMIT {chunk}", (last_rowid,)).fetchall()
                        if not rows: break
                        last_rowid = rows[-1][0]
                        recoded = list(pool.map(recode, [r[1:] for r in rows], chunksize=64))
                        c.executemany(f"INSERT OR REPLACE INTO compact.{t} ({cols}) VALUES (?, ?, ?)", recoded)
                        conn.commit()
                        done += len(rows)
                        now = time.time()
                        if done >= total or now - last_log >= 15.0:
                            last_log = now
                            el = now - t0
                            rate = done / el if el > 0 else 0
                            eta = (total - done) / rate if rate > 0 else 0
                            try: new_sz = os.path.getsize(new_path)
                            except OSError: new_sz = 0
                            msg = f"📦 Пересборка БД: {label} {done}/{total} ({done * 100 // total}%, осталось ~{eta / 60:.1f} мин, новая база: {_human_size(new_sz)})..."
                            print(msg); state.add_log(msg)

            # Индексы
            c.execute('CREATE INDEX compact.idx_files_path ON files(path)')
            c.execute('CREATE INDEX compact.idx_nsfw_hash ON nsfw_cache(hash)')
            c.execute('CREATE INDEX compact.idx_emb_hash ON emb_cache(hash)')
            c.execute('CREATE INDEX compact.idx_face_hash ON face_cache(hash)')
            c.execute('CREATE INDEX compact.idx_tags_hash ON tags_cache(hash)')

            # Проверки перед подменой
            c.execute("PRAGMA compact.integrity_check")
            res = c.fetchone()[0]
            if res != 'ok': raise Exception(f"integrity_check новой базы: {res}")
            for t in ('emb_cache', 'files', 'face_cache', 'tags_cache', 'nsfw_cache', 'aes_cache', 'phash_cache'):
                c.execute(f"SELECT COUNT(*) FROM {t}"); old_n = c.fetchone()[0]
                c.execute(f"SELECT COUNT(*) FROM compact.{t}"); new_n = c.fetchone()[0]
                if old_n != new_n: raise Exception(f"Расхождение строк в {t}: {old_n} != {new_n}")
            conn.commit()
            c.execute("DETACH DATABASE compact")
        except Exception:
            try: conn.rollback()
            except Exception: pass
            try:
                c.execute("DETACH DATABASE compact")
            except Exception: pass
            self._remove_db_file(new_path, "временный файл пересборки")
            raise

        # Подмена файла (короткое окно, когда соединение закрыто)
        conn.close()
        try:
            os.replace(self.db_path, bak_path)
            os.replace(new_path, self.db_path)
        except Exception:
            # Пытаемся вернуть всё как было
            if os.path.exists(bak_path) and not os.path.exists(self.db_path):
                os.replace(bak_path, self.db_path)
            raise
        finally:
            # Сателлиты старого файла могли остаться (нечистое закрытие) — с новым файлом
            # они несовместимы, поэтому убираем до переподключения
            for p in (self.db_path + '-wal', self.db_path + '-shm'):
                if os.path.exists(p):
                    try: os.remove(p)
                    except Exception: pass
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._apply_pragmas()
            self._migrate_if_needed()
            self._init_tables()
        self._remove_db_file(bak_path, "старую базу-бэкап")

    def close(self): self.conn.close()

class FilesCache:
    FILE_NAME = 'dir_cache.json'
    # Допуск при сравнении mtime папок, сек: покрывает FAT (2 с) и сетевые шары.
    MTIME_TOLERANCE_SEC = 2.0

    def __init__(self):
        self._data = self._load_cache()

    def _load_cache(self):
        if not os.path.isfile(self.FILE_NAME): return {}
        try:
            with open(self.FILE_NAME, 'r', encoding='utf-8') as f: return json.load(f)
        except json.JSONDecodeError: return {}

    def save_cache(self):
        with open(self.FILE_NAME, 'w', encoding='utf-8') as f:
            # Компактный JSON: без indent файл индекса в разы меньше и пишется быстрее
            json.dump(self._data, f, separators=(',', ':'))

    def _normalize_entry(self, entry):
        """Старый формат значения: список путей. Новый: {'files': [...], 'mtimes': {папка: mtime}}."""
        if isinstance(entry, dict): return entry.get('files'), (entry.get('mtimes') or {})
        return entry, {}

    def list_files(self, directory):
        """Список файлов из кэша или None (кэша нет / устарел). Валидация ДЕШЁВАЯ:
        сравниваются только mtime папок (метаданные), файлы не открываются и не
        хешируются. Перемещение/копирование файлов в папку меняет mtime этой папки
        -> листинг мгновенно инвалидируется -> при следующем скане os.walk увидит
        новые пути (без этого перемещённые внутрь файлы оставались бы невидимыми)."""
        entry = self._data.get(directory, None)
        if entry is None: return None
        files, mtimes = self._normalize_entry(entry)
        if files is None: return None
        if mtimes:
            for sub, mt in mtimes.items():
                try:
                    if abs(os.stat(sub).st_mtime - float(mt)) > self.MTIME_TOLERANCE_SEC:
                        return None
                except OSError:
                    return None
        return files

    def store_files(self, directory, files_list, dir_mtimes=None):
        self._data[directory] = {'files': files_list, 'mtimes': dict(dir_mtimes or {})}

# Потоки декодирования в движках (PIL/PyAV отпускают GIL): 2 -> до 4 — GPU успевает больше.
# RAM по-прежнему ограничена окном фьючерсов (batch*2), растёт только параллелизм распаковки.
# Потоки декодирования: по умолчанию 2..4 (PIL/PyAV отпускают GIL). Можно ограничить вручную
# переменной окружения MM_DEC_WORKERS (например, строка "set MM_DEC_WORKERS=2" в run.bat
# перед запуском python), если во время индексации нужно освободить процессор другим задачам.
_DEC_WORKERS = max(2, min(4, (os.cpu_count() or 4)))
try:
    _env_dec = int(os.environ.get('MM_DEC_WORKERS', '0') or '0')
    if _env_dec > 0:
        _DEC_WORKERS = max(1, min(16, _env_dec))
except Exception:
    pass

def _readahead_budget_bytes():
    """RAM-бюджет префетча чтения в байтах (env MM_READAHEAD_MB, 0 = выключить).
    Дефолт 384 МБ: читатель успевает убегать вперёд от декодеров, RAM стоит недорого."""
    try:
        mb = int(os.environ.get('MM_READAHEAD_MB', '384') or '384')
    except Exception:
        mb = 384
    return max(0, mb) * 1024 * 1024

class _FileBytesBuffer:
    """Последовательный префетч байтов файлов в ограниченный RAM-буфер.
    Зачем: на HDD десятки параллельных случайных чтений (по одному на декодерный
    поток) превращаются в seek-шторм — диск отдаёт малую долю пропускной способности.
    Здесь ОДИН фоновый поток читает файлы ПОДРЯД в отсортированном порядке путей
    (они идут по директориям) — чтение почти последовательное, а декодеры берут
    байты из RAM и вообще не трогают диск. Только изображения; видео (большие
    файлы) читается декодером с диска как раньше. Файл, запрошенный декодером
    до того, как его успел прочитать префетч, читается с диска (фолбэк)."""

    def __init__(self, paths, budget_bytes, img_exts):
        self._paths = [p for p in paths if os.path.splitext(p)[1].lower() in img_exts]
        self._budget = max(0, int(budget_bytes))
        self._buf = {}           # path -> bytes
        self._consumed = set()   # пути, которые декодер уже запросил
        self._bytes = 0
        self._stopped = False
        self._cond = threading.Condition()
        self._thread = None

    def start(self):
        if self._budget <= 0 or not self._paths:
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name='readahead-bytes')
        self._thread.start()

    def stop(self):
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
            self._buf.clear()
            self._bytes = 0

    def take(self, path):
        """Декодер запрашивает байты пути: bytes, либо None (читать с диска как раньше)."""
        with self._cond:
            self._consumed.add(path)
            data = self._buf.pop(path, None)
            if data is not None:
                self._bytes -= len(data)
                self._cond.notify_all()
            return data

    def _run(self):
        for p in self._paths:
            if self._stopped: break
            with self._cond:
                if p in self._consumed: continue
            try:
                sz = os.path.getsize(p)
            except Exception:
                continue
            if sz <= 0 or sz > self._budget // 2:
                continue  # слишком большой файл — читается декодером напрямую
            with self._cond:
                while not self._stopped and self._bytes + sz > self._budget:
                    self._cond.wait(timeout=0.5)
                if self._stopped: break
            try:
                with open(p, 'rb') as f:
                    data = f.read()
            except Exception:
                continue
            with self._cond:
                if self._stopped or p in self._consumed:
                    continue  # декодер уже прочитал сам — не дублируем в RAM
                self._buf[p] = data
                self._bytes += len(data)

class MediaCache:
    # Потолок RAM при включённом кэше декодированных медиа: при превышении вытесняются
    # самые старые записи (LRU) — иначе на большой библиотеке кэш растёт неограниченно
    MAX_RAM_BYTES = 2 * 1024 * 1024 * 1024  # 2 ГБ

    def __init__(self):
        self.enabled = False
        self.compress = False
        self.cache = OrderedDict()   # LRU: свежие записи в конце, вытеснение с начала
        self._ram_bytes = 0

    def clear(self):
        self.cache.clear()
        self._ram_bytes = 0
        gc.collect()

    def _cache_store(self, key, value, nbytes):
        if key in self.cache:
            try: self._ram_bytes -= self.cache.pop(key)[1]
            except Exception: pass
        self.cache[key] = (value, max(0, nbytes))
        self._ram_bytes += max(0, nbytes)
        while self._ram_bytes > self.MAX_RAM_BYTES and self.cache:
            _k, (_v, _n) = self.cache.popitem(last=False)
            self._ram_bytes -= _n

    def _cache_fetch(self, key):
        item = self.cache.get(key)
        if item is None: return None
        try: self.cache.move_to_end(key)
        except Exception: pass
        return item[0]

    def _compress_img(self, img):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def _decompress_img(self, bytes_data):
        return Image.open(io.BytesIO(bytes_data)).convert("RGB")

    def _get_bucket_size(self, w, h, max_dim, patch_size=28):
        scale = min(max_dim / w, max_dim / h)
        if scale > 1.0: scale = 1.0
        new_w = max(patch_size, int(round((w * scale) / patch_size) * patch_size))
        new_h = max(patch_size, int(round((h * scale) / patch_size) * patch_size))
        return new_w, new_h

    def get_image(self, path, max_dim, data=None, max_cap=None):
        cache_key = (path, max_dim, max_cap)
        if self.enabled:
            cached = self._cache_fetch(cache_key)
            if cached is not None:
                return self._decompress_img(cached) if self.compress else cached
        try:
            # data: байты из префетч-буфера (HDD-дружелюбное чтение); None -> с диска.
            # Декодирование (включая draft() для JPEG/MPO) идентично в обоих случаях.
            image = Image.open(io.BytesIO(data)) if data is not None else Image.open(path)
            # JPEG/MPO: декод сразу в уменьшенном масштабе (DCT 1/2..1/8) — в 2-4 раза быстрее
            # распаковка и в разы меньше RAM на больших фото; итог всё равно приводится
            # к bucket-размеру, поэтому результаты моделей не меняются.
            try:
                if image.format in ("JPEG", "MPO") and max(image.width, image.height) > max_dim:
                    image.draft("RGB", (max_dim, max_dim))
            except Exception:
                pass
            image = image.convert("RGB")
            # Кап разрешения: PNG/WebP не умеют draft()-декод JPEG и распаковываются
            # целиком — после декода ужимаем целочисленным reduce() до капа. Модели
            # всё равно видят ~448px, а ресайз гигантских кадров дешевеет в разы.
            if max_cap and int(max_cap) > 0 and max(image.width, image.height) > int(max_cap):
                try: image = image.reduce(-(-max(image.width, image.height) // int(max_cap)))
                except Exception: pass
            new_w, new_h = self._get_bucket_size(image.width, image.height, max_dim)
            resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
            if self.enabled:
                if self.compress:
                    _b = self._compress_img(resized)
                    self._cache_store(cache_key, _b, len(_b))
                else:
                    self._cache_store(cache_key, resized, new_w * new_h * 3)
            return resized
        except Exception:
            return None

    def get_video_frames(self, path, max_dim, video_frames, max_cap=None):
        cache_key = (path, max_dim, video_frames, max_cap)
        if self.enabled:
            cached = self._cache_fetch(cache_key)
            if cached is not None:
                return[self._decompress_img(b) for b in cached] if self.compress else cached
        try:
            num_extract = max(1, video_frames)
            extracted = self._extract_frames_by_time(path, num_extract)
            if extracted is None:
                # Фолбэк: последовательное декодирование (старое поведение)
                extracted = []
                with av.open(path) as container:
                    stream = container.streams.video[0]
                    try: stream.thread_type = "AUTO"
                    except Exception: pass
                    total_frames = stream.frames or 100
                    step = max(1, total_frames // num_extract)
                    target_indices = {min(i * step, total_frames - 1) for i in range(num_extract)}
                    
                    for i, frame in enumerate(container.decode(video=0)):
                        if i in target_indices:
                            extracted.append(frame.to_image().convert("RGB"))
                            target_indices.remove(i)
                        if not target_indices: break
                        
            if not extracted: return None
            while len(extracted) < num_extract: extracted.append(extracted[-1])
            # Кап разрешения — как в get_image: 4K-кадр дешевле уменьшить reduce() перед ресайзом в bucket
            if max_cap and int(max_cap) > 0 and max(extracted[0].width, extracted[0].height) > int(max_cap):
                try:
                    _rf = -(-max(extracted[0].width, extracted[0].height) // int(max_cap))
                    extracted = [fr.reduce(_rf) for fr in extracted]
                except Exception: pass
            new_w, new_h = self._get_bucket_size(extracted[0].width, extracted[0].height, max_dim)
            resized =[img.resize((new_w, new_h), Image.Resampling.BILINEAR) for img in extracted]
            if self.enabled:
                if self.compress:
                    _b = [self._compress_img(img) for img in resized]
                    self._cache_store(cache_key, _b, sum(len(x) for x in _b))
                else:
                    self._cache_store(cache_key, resized, sum(img.width * img.height * 3 for img in resized))
            return resized
        except Exception:
            return None

    def _extract_frames_by_time(self, path, num_extract):
        """Быстрое извлечение N равномерных кадров через seek по времени, без декодирования всего файла.
        Для длинного видео это в разы быстрее (не раскодируем гигабайты кадров ради 4-10 сэмплов).
        Возвращает None, если длительность неизвестна (тогда вызывающий код уходит в полный фолбэк)."""
        try:
            with av.open(path) as container:
                stream = container.streams.video[0]
                # Многопоточное декодирование FFmpeg (frame-threads): результат бит-в-бит тот же
                try: stream.thread_type = "AUTO"
                except Exception: pass
                duration = container.duration
                if (duration is None or duration <= 0) and stream.duration is not None and stream.time_base is not None:
                    duration = int(float(stream.duration * stream.time_base) * av.time_base)
                if not duration or duration <= 0:
                    return None
                tb = float(stream.time_base) if stream.time_base else (1.0 / av.time_base)
                dur_s = duration / av.time_base
                extracted = []
                for i in range(num_extract):
                    t_s = dur_s * (i + 0.5) / num_extract
                    target_pts = int(t_s / tb)
                    got = None
                    try:
                        container.seek(target_pts, stream=stream, backward=True)
                        # Декодируем от ключевого кадра до ближайшего к цели
                        for frame in container.decode(video=0):
                            got = frame
                            if frame.pts is not None and frame.pts >= target_pts:
                                break
                    except Exception:
                        got = None
                    if got is not None:
                        extracted.append(got.to_image().convert("RGB"))
                return extracted if extracted else None
        except Exception:
            return None


# ==========================================
# RAM-МАТРИЦА ЭМБЕДДИНГОВ (ускорение поиска)
# ==========================================
class _MatrixEntry:
    __slots__ = ('mat', 'index', 'count', 'dim', 'capacity', 'bytes')
    def __init__(self):
        self.mat = None
        self.index = {}
        self.count = 0
        self.dim = None
        self.capacity = 0
        self.bytes = 0

class EmbeddingMatrixCache:
    """RAM-кэш эмбеддингов одной модели плотной float32-матрицей. Каждый НОВЫЙ текстовый
    запрос больше не перечитывает все блобы из SQLite: первый запрос наполняет матрицу,
    следующие считают косинус matmul'ом по памяти. Вытеснение — LRU по модели,
    суммарный потолок EMB_RAM_BUDGET."""
    EMB_RAM_BUDGET = 2 * 1024 * 1024 * 1024  # 2 ГБ на все модели

    def __init__(self, db_cache):
        self.db_cache = db_cache
        self.lock = threading.Lock()
        self._entries = OrderedDict()  # cache_key -> _MatrixEntry (LRU)
        self._total_bytes = 0

    def _evict(self):
        while self._entries and self._total_bytes > self.EMB_RAM_BUDGET:
            _k, _e = self._entries.popitem(last=False)
            self._total_bytes -= _e.bytes

    def _append(self, entry, h, vec):
        dim = int(vec.shape[0])
        if entry.mat is None:
            entry.dim = dim
            entry.capacity = max(4096, dim)
            entry.mat = np.empty((entry.capacity, dim), dtype=np.float32)
            entry.bytes = int(entry.mat.nbytes)
            self._total_bytes += entry.bytes
        if dim != entry.dim: return False
        if h in entry.index: return True
        if entry.count >= entry.capacity:
            _new_cap = entry.capacity * 2
            _new = np.empty((_new_cap, entry.dim), dtype=np.float32)
            _new[:entry.count] = entry.mat[:entry.count]
            self._total_bytes -= entry.bytes
            entry.mat = _new
            entry.capacity = _new_cap
            entry.bytes = int(_new.nbytes)
            self._total_bytes += entry.bytes
        entry.mat[entry.count] = vec
        entry.index[h] = entry.count
        entry.count += 1
        return True

    def get_rows(self, cache_key, hashes):
        """{hash: np.ndarray float32} по всем хешам, найденным в RAM или БД.
        Недостающие хеши подгружаются из emb_cache и добавляются в матрицу."""
        result = {}
        uniq = [h for h in dict.fromkeys(hashes) if h]
        if not uniq: return result
        with self.lock:
            if cache_key in self._entries: self._entries.move_to_end(cache_key)
            entry = self._entries.get(cache_key)
            if entry is None:
                entry = _MatrixEntry()
                self._entries[cache_key] = entry
            missing = [h for h in uniq if h not in entry.index]
            if missing:
                loaded = self.db_cache.get_image_features_batch(cache_key, missing)
                self._evict()
                for h in missing:
                    vec = loaded.get(h)
                    if vec is None: continue
                    vec = np.asarray(vec, dtype=np.float32).flatten()
                    if self._append(entry, h, vec) and h in entry.index:
                        result[h] = entry.mat[entry.index[h]]
                self._evict()
            for h in uniq:
                if h in entry.index:
                    result[h] = entry.mat[entry.index[h]]
        return result

media_cache = MediaCache()

def _fmt_eta(sec):
    """Секунды -> 'М:СС' или 'Ч:ММ:СС'."""
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

_BENCH_LOCK = threading.Lock()
_BENCH_JSONL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmarks.jsonl')
_BENCH_TABS = (('Умный поиск', 'Search'), ('Эстетика', 'Aesthetic'), ('NSFW', 'NSFW'),
               ('Лица', 'Face'), ('Теги', 'Tags'), ('pHash', 'Dupes'), ('Дубликаты', 'Dupes'),
               ('AI сортировка', 'Cluster'), ('Индексатор', 'Cache'), ('Датасеты', 'Chars'))


def _bench_jsonl(rec):
    """Machine-readable benchmark record appended to benchmarks.jsonl next to the app."""
    try:
        with _BENCH_LOCK:
            with open(_BENCH_JSONL_PATH, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
    except Exception:
        pass


def _bench_line(tab, op, count, unit, t0):
    """Human-readable benchmark line in the program log + jsonl record."""
    el = max(1e-6, time.time() - t0)
    rate = (float(count) / el) if count else 0.0
    state.add_log(f"[Бенчмарк] {tab}: {op} — {count} {unit} за {el:.1f} с, {rate:.1f} {unit}/с")
    _bench_jsonl({'ts': datetime.datetime.now().isoformat(timespec='seconds'),
                  'tab': tab, 'op': op, 'count': int(count), 'unit': unit,
                  'seconds': round(el, 2), 'rate': round(rate, 2)})


class _SpeedMeter:
    """Замер скорости индексации: живая скорость + ETA в строке статуса,
    периодические замеры в лог (раз в log_interval секунд) и финальная сводка.
    Позволяет честно сравнивать настройки (батч, разрешение, кадры) по 'файл/с'."""
    def __init__(self, total, label, unit="файл", log_interval=5.0, tab=None):
        self.total = max(0, int(total))
        self.label = label
        self.unit = unit
        self.log_interval = log_interval
        self.t0 = time.monotonic()
        self.done = 0
        self._last_log = self.t0
        self._phase_sec = {}     # фазы main-потока: 'инференс' (encode+синк .cpu()), 'БД'
        self._batches = 0        # вызовов encode() было
        self._batch_items = 0    # суммарно элементов в них (для среднего фактического батча)
        self.tab = tab

    def tick(self, n=1):
        self.done += n
        now = time.monotonic()
        if self.log_interval and now - self._last_log >= self.log_interval and self.done:
            self._last_log = now
            el = max(1e-6, now - self.t0)
            rate = self.done / el
            _r = f"{rate:.1f}" if rate < 100 else f"{rate:.0f}"
            _eta = _fmt_eta((self.total - self.done) * el / self.done) if self.total > self.done else "—"
            state.add_log(f"⚡ {self.label}: {self.done}/{self.total} ({_r} {self.unit}/с, осталось ~{_eta}){self._diag_tail()}")

    def add_phase(self, name, seconds):
        """Накопление времени фазы main-потока: 'инференс' = encode()+синк .cpu(),
        'БД' = запись кэша. Позволяет в живом логе видеть, где реально уходит время."""
        try: self._phase_sec[name] = self._phase_sec.get(name, 0.0) + max(0.0, float(seconds))
        except Exception: pass

    def add_batch(self, n_items):
        """Учёт ФАКТИЧЕСКОГО размера батча: показывает, доходит ли batch_size из UI
        до модели (раньше бакеты по точному размеру файла рвали батчи на куски)."""
        try:
            self._batches += 1
            self._batch_items += max(1, int(n_items))
        except Exception: pass

    def _diag_tail(self):
        """Хвост диагностики: ' | батч ~61 | инференс 74% · БД 5%'. Остаток до 100% -
        ожидание декода/прочее: малая доля 'инференс' означает, что GPU НЕ является
        узким местом и дальнейший рост батча скорость почти не изменит."""
        try:
            parts =[]
            if self._batches:
                parts.append(f"батч ~{max(1, round(self._batch_items / self._batches))}")
            el = time.monotonic() - self.t0
            if self._phase_sec and el > 0 and self.done:
                for _name in ('инференс', 'БД'):
                    if _name in self._phase_sec:
                        parts.append(f"{_name} {min(100, round(100 * self._phase_sec[_name] / el))}%")
            return (" | " + " · ".join(parts)) if parts else ""
        except Exception:
            return ""

    def suffix(self):
        """Хвост для строки статуса: ' | 23.4 файл/с | ~осталось 2:35'."""
        try:
            el = time.monotonic() - self.t0
            if el <= 0 or self.done <= 0: return ""
            rate = self.done / el
            s = f" | {rate:.1f} {self.unit}/с" if rate < 100 else f" | {rate:.0f} {self.unit}/с"
            if self.total > self.done:
                s += f" | ~осталось {_fmt_eta((self.total - self.done) * el / self.done)}"
            s += self._diag_tail()
            return s
        except Exception:
            return ""

    def finish(self, cancelled=False):
        if getattr(self, '_finished', False):
            return
        self._finished = True
        el = time.monotonic() - self.t0
        if self.done and el > 0.005:
            rate = self.done / el
            _r = f"{rate:.1f}" if rate < 100 else f"{rate:.0f}"
            _b = f", батч ~{max(1, round(self._batch_items / self._batches))}" if self._batches else ""
            state.add_log(f"{'⏹' if cancelled else '✅'} {self.label}: готово {self.done} за {_fmt_eta(el)} (средняя {_r} {self.unit}/с{_b})")
            _tab = self.tab or next((t for p, t in _BENCH_TABS if self.label.startswith(p)), '—')
            state.add_log(f"[Бенчмарк] {_tab}: {self.label} — {self.done} {self.unit} за {el:.1f} с, {rate:.1f} {self.unit}/с")
            _bench_jsonl({'ts': datetime.datetime.now().isoformat(timespec='seconds'),
                          'tab': _tab, 'op': self.label, 'count': int(self.done), 'unit': self.unit,
                          'seconds': round(el, 2), 'rate': round(rate, 2),
                          'cancelled': bool(cancelled),
                          'phases': {k: round(v, 2) for k, v in self._phase_sec.items()}})



def _cuda_bf16_supported():
    """bf16 реально ускоряет только на Ampere+ (sm_80+, RTX 30xx и новее). На GTX 10xx/16xx
    и RTX 20xx bf16-ядра отсутствуют: PyTorch эмулирует их в разы медленнее fp32.
    Для таких GPU нужен float16 (tensor cores на RTX 20xx+, fp16-ядра на GTX 16xx)."""
    try:
        if not torch.cuda.is_available(): return False
        p = torch.cuda.get_device_properties(0)
        return (p.major, p.minor) >= (8, 0)
    except Exception:
        return False

def _cuda_fast_dtype():
    """Оптимальный dtype инференса для текущего GPU: bfloat16 на Ampere+, иначе float16."""
    return torch.bfloat16 if _cuda_bf16_supported() else torch.float16

def _emb_batch_sort_key(item):
    """Ключ сортировки элементов батча по площади: соседние размеры -> минимум padding'а
    у VL-процессора с динамическим разрешением. Изображения (PIL) по (площадь, ширина),
    затем видео-стеки {"video": (T,H,W,C)}, тексты - в конце списка."""
    doc = item[1]
    try:
        if isinstance(doc, Image.Image):
            return (0, doc.width * doc.height, doc.width)
        if isinstance(doc, dict):
            sh = doc.get('video').shape  # (T, H, W, C)
            return (1, int(sh[1]) * int(sh[2]), int(sh[2]))
    except Exception:
        pass
    return (2, 0, 0)

def _flush_emb_batch(engine, model, cache_key, path_to_hash, c_paths, c_docs, meter=None):
    """Кодирует один накопленный батч и пишет эмбеддинги в кэш (общая для build_cache).
    Фазы замеряются в _SpeedMeter: 'инференс' - encode()+синхронный перенос .cpu(),
    'БД' - save_image_features_batch. Если доля 'инференс' мала при большом батче -
    узкое место в декоде/диске, а не в GPU."""
    if not c_paths:
        return
    try:
        _t = time.monotonic()
        feats_batch = model.encode(c_docs, batch_size=len(c_docs), convert_to_tensor=True).cpu()
        if meter is not None: meter.add_phase('инференс', time.monotonic() - _t)
        batch_rows =[]
        for p, feats in zip(c_paths, feats_batch):
            h = path_to_hash.get(p)
            if h: batch_rows.append((h, feats))
        _t = time.monotonic()
        engine.db_cache.save_image_features_batch(cache_key, batch_rows)
        if meter is not None:
            meter.add_phase('БД', time.monotonic() - _t)
            meter.add_batch(len(c_docs))
    except Exception as e: engine.log(f"Ошибка батча эмбеддингов: {e}")

# ==========================================
# 2. ДВИЖОК ПОИСКА
# ==========================================
class SearchEngine:
    def __init__(self, log_callback, progress_callback):
        self.log = log_callback
        self.progress = progress_callback
        self.files_cache = FilesCache()
        self.db_cache = DatabaseCache()
        # Лог дедупликации: DBCache сообщает об экономии через общий лог приложения
        self.db_cache._notify = self.log
        # Опция "Проверять изменения файлов (mtime)" — переживает рестарт из config.json
        try: self.db_cache.verify_mtime = bool(load_config().get('verify_mtime', False))
        except Exception: pass
        self.emb_matrix = EmbeddingMatrixCache(self.db_cache)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            # bf16 только на Ampere+ (sm_80+); на старых GPU float16 в 2-4 раза быстрее bf16-эмуляции.
            self.model_kwargs = {"torch_dtype": _cuda_fast_dtype(), "attn_implementation": "sdpa"}
            try:
                # TF32 ускоряет оставшиеся fp32-операции на Ampere+ (точность косинуса не страдает)
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                _p = torch.cuda.get_device_properties(0)
                _dt = 'bfloat16' if self.model_kwargs["torch_dtype"] == torch.bfloat16 else 'float16'
                self.log(f"GPU: {_p.name} (sm_{_p.major}{_p.minor}) | dtype моделей: {_dt} | attention: sdpa | TF32: on")
            except Exception: pass
        else:
            self.model_kwargs = {}
        self.embedding_model = None
        self.current_emb_model_state = None
        self.rerank_model = None
        self.current_rerank_state = None
        self.emb_size = 512
        self.rerank_size = 800
        self.video_frames = 4
        self.quant_mode = "None"
        self.cancel_flag = False

    def cancel(self): self.cancel_flag = True

    def _download_model(self, model_name):
        local_dir = os.path.join(current_dir, "models", model_name.replace("/", "_"))
        if not os.path.exists(local_dir) or not os.listdir(local_dir):
            self.log(f"Скачивание модели {model_name}...")
            try:
                snapshot_download(repo_id=model_name, local_dir=local_dir, local_dir_use_symlinks=False)
            except TypeError:
                # Новые версии huggingface_hub убрали параметр local_dir_use_symlinks
                snapshot_download(repo_id=model_name, local_dir=local_dir)
        return local_dir

    def _unload_embedding_model(self):
        if self.embedding_model is not None:
            self.log(f"Выгрузка модели эмбеддингов из VRAM...")
            del self.embedding_model
            self.embedding_model = None
            self.current_emb_model_state = None
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    def _unload_rerank_model(self):
        if self.rerank_model is not None:
            self.log(f"Выгрузка reranker из VRAM...")
            del self.rerank_model
            self.rerank_model = None
            self.current_rerank_state = None
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    def _get_rerank_model(self, rerank_model_name):
        """Кэшируемый загрузчик reranker'а: модель грузится один раз и остаётся в VRAM,
        пока не понадобится другая модель (раньше CrossEncoder пересоздавался на КАЖДЫЙ поиск)."""
        current_state = f"{rerank_model_name}_{self.quant_mode}"
        if self.current_rerank_state != current_state or self.rerank_model is None:
            self._unload_embedding_model()
            self._unload_rerank_model()
            kwargs = dict(self.model_kwargs)
            kwargs = self._apply_quantization(kwargs)
            local_path = self._download_model(rerank_model_name)
            self.log(f"Загрузка reranker {rerank_model_name} в VRAM...")
            self.rerank_model = CrossEncoder(local_path, device=self.device, model_kwargs=kwargs, trust_remote_code=True)
            self.current_rerank_state = current_state
        return self.rerank_model

    def _apply_quantization(self, kwargs):
        if self.quant_mode != "None" and self.device == "cuda":
            kwargs["device_map"] = {"": self.device}
            try:
                from transformers import BitsAndBytesConfig
                if self.quant_mode == "8-bit":
                    kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                elif self.quant_mode == "4-bit":
                    kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16
                    )
            except ImportError:
                self.log("⚠️ ОШИБКА: Для квантования установите пакеты: pip install bitsandbytes accelerate")
        return kwargs

    def _load_nsfw_embedding_model(self, base_path, adapter_path, model_name, kwargs):
        """Загружает NSFW-модель: LoRA-адаптер поверх базовой Qwen3-VL-Embedding.

        NSFW-версии (например, Hyphonical/Qwen3-VL-Embedding-2B-NSFW) не содержат
        весов базовой модели - только adapter_model.safetensors. Способ 1 опирается
        на нативную поддержку PEFT в sentence-transformers 6.x / transformers 5.x:
        наличие adapter_config.json заставляет их самих скачать базу и наложить
        адаптер. При неудаче - способ 2: грузим базу вручную и подключаем адаптер.
        """
        # Способ 1: нативная загрузка адаптера (ST/transformers сами подтянут базу)
        try:
            st = SentenceTransformer(adapter_path, device=self.device, model_kwargs=kwargs, trust_remote_code=True)
            self.log(f"NSFW-адаптер {model_name} подключен (нативная загрузка PEFT).")
            return st
        except Exception as e:
            self.log(f"Нативная загрузка адаптера не удалась: {e}")
            # Неудачная попытка могла оставить частично загруженные веса в VRAM:
            # без очистки вторая попытка гарантированно ловит CUDA OOM (наблюдалось на 16 ГБ)
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            self.log("Пробуем загрузить базу и подключить LoRA-адаптер вручную через peft...")

        # Способ 2: база + PEFT-обёртка с адаптером
        try:
            from peft import PeftModel
            st = SentenceTransformer(base_path, device=self.device, model_kwargs=kwargs, trust_remote_code=True)
            first = st._first_module()  # модуль Transformer внутри SentenceTransformer
            auto_model = getattr(first, 'transformers_model', None)
            if auto_model is None:
                auto_model = getattr(first, 'auto_model', None)
            if auto_model is None:
                auto_model = getattr(first, 'model', None)

            peft_model = PeftModel.from_pretrained(auto_model, adapter_path, is_trainable=False)
            if self.quant_mode != "None":
                # В квантованные (bitsandbytes) веса LoRA влить нельзя - оставляем активную обёртку
                if hasattr(first, 'model') and not isinstance(getattr(first, 'model'), property):
                    first.model = peft_model
                else:
                    first.auto_model = peft_model
                self.log("NSFW-адаптер подключен поверх квантованной базы (без слияния весов).")
            else:
                # Сливаем LoRA в веса базы: без обёртки быстрее на инференсе
                merged = peft_model.merge_and_unload()
                if hasattr(first, 'model') and not isinstance(getattr(first, 'model'), property):
                    first.model = merged
                else:
                    first.auto_model = merged
                self.log("NSFW-адаптер загружен и влит в веса базовой модели.")
            return st
        except Exception as e2:
            self.log(f"ОШИБКА: не удалось подключить NSFW-адаптер {model_name}: {e2}")
            # Частично загруженная база/адаптер остаются в VRAM и "съедают" гигабайты
            # до перезапуска приложения — чистим немедленно.
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            raise

    def _get_embedding_model(self, model_name):
        current_state = f"{model_name}_{self.quant_mode}"
        if self.current_emb_model_state != current_state or self.embedding_model is None:
            self._unload_embedding_model()
            self._unload_rerank_model()
            kwargs = dict(self.model_kwargs)
            kwargs = self._apply_quantization(kwargs)

            adapter_base = NSFW_ADAPTER_BASE.get(model_name)
            if adapter_base:
                # NSFW-модель - это LoRA-адаптер поверх базовой модели
                base_path = self._download_model(adapter_base)
                adapter_path = self._download_model(model_name)
                self.log(f"Загрузка NSFW-адаптера {model_name} поверх базы {adapter_base}...")
                self.embedding_model = self._load_nsfw_embedding_model(base_path, adapter_path, model_name, kwargs)
            else:
                local_model_path = self._download_model(model_name)
                self.log(f"Загрузка модели {model_name} в VRAM...")
                self.embedding_model = SentenceTransformer(local_model_path, device=self.device, model_kwargs=kwargs, trust_remote_code=True)
            self.current_emb_model_state = current_state
        return self.embedding_model

    def _gather_files(self, dir_paths, allowed_exts):
        if isinstance(dir_paths, str):
            dirs =[d.strip() for d in dir_paths.replace('\r', '\n').split('\n') if d.strip()]
        else:
            dirs = dir_paths
            
        all_gathered =[]
        all_supported = SUPPORTED_IMAGES + SUPPORTED_VIDEOS + SUPPORTED_TEXTS
        
        for d_path in dirs:
            if not os.path.exists(d_path): continue
            files_list = self.files_cache.list_files(d_path)
            if files_list is None:
                self.log(f"Индексация: {d_path}...")
                files_list =[]
                dir_mtimes = {}
                for root, _, files in os.walk(d_path):
                    if self.cancel_flag: break
                    # mtime каждой пройденной папки: потом по ним дешёво валидируется кэш листинга
                    try: dir_mtimes[root] = os.stat(root).st_mtime
                    except OSError: pass
                    for file in files:
                        if file.lower().endswith(all_supported):
                            files_list.append(os.path.join(root, file))
                if not self.cancel_flag:
                    self.files_cache.store_files(d_path, files_list, dir_mtimes)
                    self.files_cache.save_cache()
            if files_list:
                all_gathered.extend(files_list)
                
        # Убираем дубли путей (на случай, если папки пересекаются) и СОРТИРУЕМ результат.
        # ВАЖНО: list(set(...)) перемешивал пути ЗАНОВО при каждом запуске (рандомизация
        # хешей строк в Python) — после рестарта сервера блоки кэширования собирались
        # из ДРУГИХ файлов, и докэширование выглядело как "индексирование сначала".
        # sorted() даёт детерминированный порядок: границы блоков совпадают между
        # запусками, и кэширование продолжается ровно с того места, где остановилось.
        all_gathered = sorted(set(all_gathered))
        return[f for f in all_gathered if f.lower().endswith(allowed_exts)]

    def _load_and_prep_file(self, file_path, phase='embedding'):
        ext = os.path.splitext(file_path)[1].lower()
        size_val = self.emb_size if phase == 'embedding' else self.rerank_size
        if ext in SUPPORTED_IMAGES:
            _buf = getattr(self, '_prefetch_buf', None)
            img = media_cache.get_image(file_path, size_val, data=_buf.take(file_path) if _buf is not None else None)
            if img:
                return img, f"{img.width}x{img.height}", 1
            return None, None, 0
        elif ext in SUPPORTED_VIDEOS:
            frames = media_cache.get_video_frames(file_path, size_val, self.video_frames)
            if frames:
                new_w, new_h = frames[0].width, frames[0].height
                stacked = np.stack([np.array(f) for f in frames])
                return {"video": stacked}, f"{new_w}x{new_h}", self.video_frames
            return None, None, 0
        elif ext in SUPPORTED_TEXTS:
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()[:2000]
                    if text.strip(): return text, "text", 1
            except: pass
        return None, None, 0

    def prepare_query(self, raw_query):
        if os.path.isfile(raw_query):
            doc_emb, _, _ = self._load_and_prep_file(raw_query, phase='embedding')
            doc_rerank, _, _ = self._load_and_prep_file(raw_query, phase='rerank')
            return doc_emb, doc_rerank
        return raw_query, raw_query

    def build_cache(self, dir_path, emb_model_name, batch_size, allowed_exts, override_files=None):
        self.cancel_flag = False
        files_list = self._gather_files(dir_path, allowed_exts) if override_files is None else[f for f in override_files if f.lower().endswith(allowed_exts)]
        cache_key = emb_model_name if self.emb_size == 512 else f"{emb_model_name}_{self.emb_size}"
        
        path_to_hash = self.db_cache.get_or_create_hashes(files_list)
        # Пакетная проверка кэша: один SELECT на чанк вместо SELECT на каждый файл
        paths_to_compute =[]
        _existing = self.db_cache.get_existing_feature_hashes(cache_key, [path_to_hash[fp] for fp in files_list if path_to_hash.get(fp)])
        for fp in files_list:
            if self.cancel_flag: break
            h = path_to_hash.get(fp)
            if h and h not in _existing:
                paths_to_compute.append(fp)
                
        # Диагностика докэширования: видно ключ (модель + разрешение) и сколько файлов уже готово.
        # Если после рестарта "уже в кэше 0" при ранее обработанной библиотеке — выбрана НЕ ТА
        # модель (селект сбросился на базовую) или другое разрешение: ключ кэша другой.
        self.log(f"Кэш эмбеддингов [{cache_key}]: уже в кэше {len(files_list) - len(paths_to_compute)} из {len(files_list)}, к обработке {len(paths_to_compute)}.")
        if not paths_to_compute or self.cancel_flag:
            self.log("Кэш эмбеддингов полностью актуален.")
            return

        model = self._get_embedding_model(emb_model_name)
        self.log(f"Кэширование поиска: обработка {len(paths_to_compute)} новых файлов...")
        processed_count, total = 0, len(paths_to_compute)
        _meter = _SpeedMeter(total, "Умный поиск (эмбеддинги)")
        preload_chunk = max(64, batch_size * 4)
        
        # Конвейер: следующий чанк декодируется в фоновом потоке, пока модель кодирует текущий —
        # GPU не простаивает в ожидании диска/PIL/PyAV между чанками.
        for buckets, _failed in self._iter_decoded_buckets(paths_to_compute, preload_chunk, 'embedding'):
            # ФИКС СКОРОСТИ: раньше каждый size-bucket (файлы одного точного размера WxH)
            # кодировался ОТДЕЛЬНЫМ вызовом encode(). При пёстрых aspect ratio чанк из сотен
            # файлов распадался на десятки бакетов по 1-10 штук: batch_size=64 фактически
            # работал как batch~5, и рост батча почти не ускорял индексацию. Теперь файлы
            # чанка сливаются в один список и сортируются по площади (_emb_batch_sort_key):
            # соседние размеры дают минимум padding'а у VL-процессора с динамическим
            # разрешением, а encode() вызывается полными батчами до batch_size.
            chunk_items =[]
            for size_key, items in buckets.items():
                chunk_items.extend(items)
            if len(chunk_items) > 1:
                chunk_items.sort(key=_emb_batch_sort_key)

            c_paths, c_docs, c_weight = [],[], 0
            for path, doc, weight in chunk_items:
                if self.cancel_flag: break
                if c_weight + weight > batch_size and len(c_docs) > 0:
                    _flush_emb_batch(self, model, cache_key, path_to_hash, c_paths, c_docs, _meter)

                    processed_count += len(c_paths)
                    _meter.tick(len(c_paths))
                    self.progress(processed_count / total, f"Кэш эмбеддингов ({processed_count}/{total})..." + _meter.suffix())
                    c_paths, c_docs, c_weight = [],[], 0

                c_paths.append(path)
                c_docs.append(doc)
                c_weight += weight

            if len(c_docs) > 0 and not self.cancel_flag:
                _flush_emb_batch(self, model, cache_key, path_to_hash, c_paths, c_docs, _meter)

                processed_count += len(c_paths)
                _meter.tick(len(c_paths))
                self.progress(processed_count / total, f"Кэш эмбеддингов ({processed_count}/{total})..." + _meter.suffix())

        _meter.finish(cancelled=self.cancel_flag)

    def _iter_decoded_buckets(self, paths_list, preload_chunk, phase='embedding'):
        """Конвейер декодирования: чанк N+1 готовится в фоновом потоке, пока основной поток
        делает инференс над чанком N (GPU не простаивает в ожидании диска/PIL/PyAV).
        Возвращает (buckets, failed_paths): buckets = {size_key: [(path, doc, weight)...]}."""
        import queue as _queue
        total = len(paths_list)
        _q = _queue.Queue(maxsize=2)
        # HDD-дружелюбное чтение: один поток читает байты изображений ПОДРЯД (пути
        # отсортированы по директориям) в RAM-буфер, декодеры берут их из памяти.
        _budget = _readahead_budget_bytes()
        _buf = None
        if _budget > 0:
            _buf = _FileBytesBuffer(paths_list, _budget, SUPPORTED_IMAGES)
            self._prefetch_buf = _buf
            _buf.start()
            if _buf._paths:
                self.log(f"Префетч чтения: {len(_buf._paths)} изображений подряд в RAM-буфер {_budget // (1024 * 1024)} МБ.")

        def _put(obj):
            while True:
                try:
                    _q.put(obj, timeout=0.5)
                    return
                except _queue.Full:
                    if self.cancel_flag: return

        def _producer():
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(32, (os.cpu_count() or 4) * 2)) as executor:
                    for i in range(0, total, preload_chunk):
                        if self.cancel_flag: break
                        chunk_paths = paths_list[i:i + preload_chunk]
                        futures = {executor.submit(self._load_and_prep_file, p, phase): p for p in chunk_paths}
                        buckets = defaultdict(list)
                        failed =[]
                        for fut in concurrent.futures.as_completed(futures):
                            path = futures[fut]
                            try:
                                doc, size_key, weight = fut.result()
                            except Exception:
                                doc, size_key, weight = None, None, 0
                            if doc is not None:
                                buckets[size_key].append((path, doc, weight))
                            else:
                                failed.append(path)
                        _put((buckets, failed))
            finally:
                _put(None)

        threading.Thread(target=_producer, daemon=True, name='decode-pipeline').start()
        try:
            while True:
                item = _q.get()
                if item is None or self.cancel_flag:
                    # Дренируем очередь, чтобы продюсер не завис на put
                    while True:
                        try: _q.get_nowait()
                        except Exception: break
                    break
                yield item
        finally:
            # Буфер освобождаем при любом исходе: исчерпание, отмена, закрытие генератора.
            if _buf is not None:
                _buf.stop()
                self._prefetch_buf = None

    def phase1_recall(self, dir_path, raw_query, query_input, top_k, emb_model_name, batch_size, allowed_exts):
        self.cancel_flag = False
        files_list = self._gather_files(dir_path, allowed_exts)
        
        results_phase1 =[]
        cache_key = emb_model_name if self.emb_size == 512 else f"{emb_model_name}_{self.emb_size}"
        cached_sims_hashes = self.db_cache.get_query_sims(cache_key, raw_query)
        path_to_hash = self.db_cache.get_or_create_hashes(files_list)
        
        self.log(f"Фильтрация {len(files_list)} файлов через кэш...")
        paths_needing_sims, paths_needing_features = [],[]
        
        for i, file_path in enumerate(files_list):
            if self.cancel_flag: break
            h = path_to_hash.get(file_path)
            if not h: continue
            
            if h in cached_sims_hashes:
                results_phase1.append((cached_sims_hashes[h], file_path))
            else:
                paths_needing_sims.append(file_path)
                
            if i % 500 == 0: 
                prog = 0.1 * (i / max(1, len(files_list)))
                self.progress(prog, f"Чтение кэша ({i}/{len(files_list)})...")
                
        if not paths_needing_sims or self.cancel_flag:
            self.log("⚡ Запрос полностью закэширован! Обход загрузки модели.")
            results_phase1.sort(key=lambda x: x[0], reverse=True)
            self.progress(0.8, "Поиск завершен.") 
            return results_phase1[:top_k]

        model = self._get_embedding_model(emb_model_name)
        self.log("Конвертация запроса в эмбеддинг...")
        query_emb = model.encode(query_input, convert_to_tensor=True).cpu().float()
        q_vec = query_emb.numpy().astype(np.float32, copy=False).flatten()
        q_norm = max(float(np.linalg.norm(q_vec)), 1e-08)
        qn = q_vec / q_norm

        # БЫСТРАЯ МАТЕМАТИКА: читаем эмбеддинги чанками и считаем косинусное сходство МАТРИЦЕЙ.
        # Раньше здесь был пофайловый torch.load + cos_sim на одну пару + .item() — сотни тысяч
        # мелких операций. Результат тот же (нормализация + скалярное произведение), но в ~100 раз быстрее.
        COMPARE_CHUNK = 8192
        sims_to_save_hashes, sims_to_save_scores = [],[]
        processed_feats = 0
        
        for i in range(0, len(paths_needing_sims), COMPARE_CHUNK):
            if self.cancel_flag: break
            chunk = paths_needing_sims[i:i + COMPARE_CHUNK]
            chunk_hashes = [path_to_hash.get(p) for p in chunk]
            # RAM-матрица: блобы читаются из БД только один раз, дальше косинус по памяти
            features_map = self.emb_matrix.get_rows(cache_key, [h for h in chunk_hashes if h])
            if not features_map:
                paths_needing_features.extend(chunk)
                continue
            rows, c_paths_chunk = [],[]
            for p, h in zip(chunk, chunk_hashes):
                if h is not None and h in features_map:
                    rows.append(features_map[h])
                    c_paths_chunk.append(p)
                else:
                    paths_needing_features.append(p)
            if not rows: continue
            try:
                X = np.stack(rows).astype(np.float32, copy=False)
                norms = np.linalg.norm(X, axis=1, keepdims=True)
                np.maximum(norms, 1e-08, out=norms)
                sims_chunk = (X / norms @ qn).astype(np.float32)
                for p, h, s in zip(c_paths_chunk, [path_to_hash[p] for p in c_paths_chunk], sims_chunk.tolist()):
                    s = float(s)
                    results_phase1.append((s, p))
                    sims_to_save_hashes.append(h)
                    sims_to_save_scores.append(s)
            except Exception as e:
                self.log(f"Ошибка батч-сравнения: {e}")
                paths_needing_features.extend(c_paths_chunk)
            processed_feats += len(c_paths_chunk)
            self.progress(0.1 + 0.05 * processed_feats / max(1, len(paths_needing_sims)), f"Сравнение с кэшем ({processed_feats}/{len(paths_needing_sims)})...")

        if sims_to_save_hashes and not self.cancel_flag:
            self.db_cache.save_query_sims(cache_key, raw_query, sims_to_save_hashes, sims_to_save_scores)

        if not paths_needing_features or self.cancel_flag:
            results_phase1.sort(key=lambda x: x[0], reverse=True)
            self.progress(0.8, "Поиск завершен.") 
            return results_phase1[:top_k]

        self.log(f"ИИ обработка новых файлов: {len(paths_needing_features)} шт...")
        processed_count, total = 0, len(paths_needing_features)
        _meter = _SpeedMeter(total, "Умный поиск (эмбеддинги)", tab="Search")
        preload_chunk = max(64, batch_size * 4) 
        
        # ФИКС СКОРОСТИ: слияние size-bucket'ов чанка в один список (сортировка по площади) —
        # encode() получает полные батчи вместо обрезков по 1-10 файлов на каждый размер.
        def _flush_batch(c_paths, c_docs):
            try:
                feats_batch = model.encode(c_docs, batch_size=len(c_docs), convert_to_tensor=True).cpu().float()
                X = feats_batch.numpy().astype(np.float32, copy=False)
                norms = np.linalg.norm(X, axis=1, keepdims=True)
                np.maximum(norms, 1e-08, out=norms)
                sims_batch = (X / norms @ qn).astype(np.float32)
                batch_rows, c_hashes, sims_to_save = [],[],[]
                for p, feats, sim in zip(c_paths, feats_batch, sims_batch):
                    h = path_to_hash.get(p)
                    if h:
                        batch_rows.append((h, feats))
                        c_hashes.append(h)
                        sim = float(sim)
                        sims_to_save.append(sim)
                        results_phase1.append((sim, p))
                self.db_cache.save_image_features_batch(cache_key, batch_rows)
                self.db_cache.save_query_sims(cache_key, raw_query, c_hashes, sims_to_save)
            except Exception as e: self.log(f"Ошибка батча: {e}")

        # Конвейер: следующий чанк декодируется в фоновом потоке, пока модель кодирует текущий.
        for buckets, failed in self._iter_decoded_buckets(paths_needing_features, preload_chunk, 'embedding'):
            if failed:
                try:
                    _fh = [path_to_hash[p] for p in failed if path_to_hash.get(p)]
                    if _fh: self.db_cache.save_query_sims(cache_key, raw_query, _fh, [0.0] * len(_fh))
                except Exception: pass

            chunk_items =[]
            for size_key, items in buckets.items():
                chunk_items.extend(items)
            if len(chunk_items) > 1:
                chunk_items.sort(key=_emb_batch_sort_key)

            c_paths, c_docs, c_weight = [],[], 0
            for path, doc, weight in chunk_items:
                if self.cancel_flag: break
                if c_weight + weight > batch_size and len(c_docs) > 0:
                    _flush_batch(c_paths, c_docs)
                    processed_count += len(c_paths)
                    _meter.tick(len(c_paths))
                    self.progress(0.1 + 0.7 * (processed_count / total), f"Инференс ({processed_count}/{total})...")
                    c_paths, c_docs, c_weight = [],[], 0

                c_paths.append(path)
                c_docs.append(doc)
                c_weight += weight

            if len(c_docs) > 0 and not self.cancel_flag:
                _flush_batch(c_paths, c_docs)
                processed_count += len(c_paths)
                _meter.tick(len(c_paths))
                self.progress(0.1 + 0.7 * (processed_count / total), f"Инференс ({processed_count}/{total})...")

        _meter.finish(cancelled=self.cancel_flag)
        results_phase1.sort(key=lambda x: x[0], reverse=True)
        return results_phase1[:top_k]


        if not top_candidates or self.cancel_flag: return top_candidates
        cache_key = rerank_model_name if self.rerank_size == 800 else f"{rerank_model_name}_{self.rerank_size}"
        
        path_to_hash = self.db_cache.get_or_create_hashes([fp for _, fp in top_candidates])
        # Пакетное чтение кэша реранкера: один SELECT на чанк вместо SELECT на каждого кандидата
        _cand_hashes = [path_to_hash[fp] for _, fp in top_candidates if path_to_hash.get(fp)]
        _cached_scores = self.db_cache.get_rerank_scores_batch(cache_key, raw_query, _cand_hashes) if _cand_hashes else {}
        final_results =[]
        docs_to_compute, paths_to_compute = [],[]
        
        for score, fp in top_candidates:
            if self.cancel_flag: break
            h = path_to_hash.get(fp)
            cached_score = _cached_scores.get(h) if h else None
            
            if cached_score is not None:
                if cached_score >= min_score: final_results.append((cached_score, fp))
            else:
                doc, _, _ = self._load_and_prep_file(fp, 'rerank') 
                if doc is not None:
                    docs_to_compute.append(doc)
                    paths_to_compute.append(fp)
                    
        if docs_to_compute and not self.cancel_flag:
            self.log(f"Reranker: глубокая обработка {len(docs_to_compute)} кандидатов...")
            reranker = self._get_rerank_model(rerank_model_name)
            
            chunk_size = 16
            processed, len_total = 0, len(docs_to_compute)
            _meter_rr = _SpeedMeter(len_total, "Умный поиск (ранжирование)", tab="Search")
            for i in range(0, len_total, chunk_size):
                if self.cancel_flag: break
                c_docs, c_paths = docs_to_compute[i:i+chunk_size], paths_to_compute[i:i+chunk_size]
                rankings = reranker.rank(query_input, c_docs, batch_size=len(c_docs))
                score_rows =[]
                for rank in rankings:
                    s = float(rank['score'])
                    fp = c_paths[rank['corpus_id']]
                    h = path_to_hash.get(fp)
                    if h: score_rows.append((h, s))
                    if s >= min_score: final_results.append((s, fp))
                self.db_cache.save_rerank_scores_batch(cache_key, raw_query, score_rows)
                
                processed += len(c_docs)
                _meter_rr.tick(len(c_docs))
                self.progress(0.8 + 0.2 * (processed / len_total), f"Rerank ({processed}/{len_total})...")

        final_results.sort(key=lambda x: x[0], reverse=True)
        if '_meter_rr' in locals(): _meter_rr.finish()
        return final_results

# ==========================================
# 3. ДВИЖКИ ЭСТЕТИКИ, NSFW, ЛИЦ И ТЕГОВ
# ==========================================
class AestheticEngine:
    def __init__(self, search_engine):
        self.se = search_engine
        self.db_cache = search_engine.db_cache
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = _cuda_fast_dtype() if self.device == "cuda" else torch.float32
        self.model = None
        self.preprocessor = None
        self.batch_size = 16
        self.max_dim = 512
        self.video_frames = 4
        self.quant_mode = "None"
        self.current_model_state = None

    def load_model(self):
        current_state = f"v2_5_{self.quant_mode}"
        if self.model is None or self.current_model_state != current_state:
            self.unload()
            self.se._unload_rerank_model()
            state.add_log(f"Загрузка модели Aesthetic Predictor на {self.device}...")
            # Принудительная скачка модели в локальную папку моделей
            kwargs = {
                "low_cpu_mem_usage": True, 
                "trust_remote_code": True,
                "cache_dir": os.path.join(current_dir, "models"),
                "torch_dtype": self.dtype
            }
            if self.device == "cuda":
                kwargs["attn_implementation"] = "sdpa"
                
            if self.quant_mode != "None" and self.device == "cuda":
                kwargs["device_map"] = {"": self.device}
                try:
                    from transformers import BitsAndBytesConfig
                    # Игнорируем кастомную голову 'layers', так как она грузится отдельно через load_state_dict
                    bnb_kwargs = {"llm_int8_skip_modules": ["layers"]} 
                    
                    if self.quant_mode == "8-bit":
                        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, **bnb_kwargs)
                    elif self.quant_mode == "4-bit":
                        kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_compute_dtype=self.dtype,
                            **bnb_kwargs
                        )
                except ImportError:
                    state.add_log("⚠️ ОШИБКА: Для квантования установите пакеты: pip install bitsandbytes accelerate")
                
            self.model, self.preprocessor = convert_v2_5_from_siglip(**kwargs)
            
            if self.quant_mode == "None":
                self.model = self.model.to(self.dtype).to(self.device)
            else:
                # Перекидываем пропущенную голову в нужный формат вручную
                if hasattr(self.model, "layers"):
                    self.model.layers.to(self.dtype).to(self.device)
                elif hasattr(self.model, "mlp"):
                    self.model.mlp.to(self.dtype).to(self.device)
                
            self.model.eval()
            self.current_model_state = current_state

    def unload(self):
        if self.model is not None:
            state.add_log(f"Выгрузка Aesthetic Predictor из VRAM...")
            del self.model
            del self.preprocessor
            self.model = None
            self.preprocessor = None
            self.current_model_state = None
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    def evaluate_media(self, directory_path, allowed_exts, override_files=None):
        all_files = self.se._gather_files(directory_path, allowed_exts) if override_files is None else[f for f in override_files if f.lower().endswith(allowed_exts)]
        path_to_hash = self.db_cache.get_or_create_hashes(all_files)
        
        image_paths =[p for p in all_files if p.lower().endswith(SUPPORTED_IMAGES)]
        video_paths =[p for p in all_files if p.lower().endswith(SUPPORTED_VIDEOS)]
        
        state.add_log(f"Найдено для оценки: {len(image_paths)} изображений, {len(video_paths)} видео.")
        results =[]
        cache_key_img = "v2_5_siglip"
        cache_key_vid = "v2_5_siglip_vid_" + str(self.video_frames)

        # Пакетная проверка кэша эстетики: два SELECT (фото/видео) вместо SELECT на каждый файл
        images_to_process, videos_to_process = [],[]
        _img_hashes = [path_to_hash[p] for p in image_paths if path_to_hash.get(p)]
        _vid_hashes = [path_to_hash[p] for p in video_paths if path_to_hash.get(p)]
        _cached_img = self.db_cache.get_aesthetic_scores_batch(cache_key_img, _img_hashes) if _img_hashes else {}
        _cached_vid = self.db_cache.get_aesthetic_scores_batch(cache_key_vid, _vid_hashes) if _vid_hashes else {}
        for p in image_paths:
            h = path_to_hash.get(p)
            if not h: continue
            cached = _cached_img.get(h)
            if cached is not None: results.append((cached[0], p, cached[1]))
            else: images_to_process.append(p)
                
        for p in video_paths:
            h = path_to_hash.get(p)
            if not h: continue
            cached = _cached_vid.get(h)
            if cached is not None: results.append((cached[0], p, cached[1]))
            else: videos_to_process.append(p)
                
        if images_to_process or videos_to_process: self.load_model()
        else:
            results.sort(key=lambda x: x[0], reverse=True)
            return results

        # --- ОБРАБОТКА ИЗОБРАЖЕНИЙ ---
        # Декодирование в фоновых потоках (окно 2 батча): GPU не простаивает в ожидании диска/PIL.
        batch_images, batch_paths = [],[]
        _total = max(1, len(images_to_process))
        _done = 0
        _meter_img = _SpeedMeter(len(images_to_process), "Эстетика (фото)")
        _todo = iter(images_to_process)
        with concurrent.futures.ThreadPoolExecutor(max_workers=_DEC_WORKERS) as _pool:
            _futures = deque()
            def _refill():
                while len(_futures) < self.batch_size * 2 and state.is_processing:
                    try: _p = next(_todo)
                    except StopIteration: return
                    _futures.append((_p, _pool.submit(media_cache.get_image, _p, self.max_dim)))
            _refill()
            while _futures and state.is_processing:
                img_path, _fut = _futures.popleft()
                _refill()
                _done += 1
                _meter_img.tick()
                state.status_text = f"Подготовка фото: {Path(img_path).name} ({_done}/{len(images_to_process)})" + _meter_img.suffix()
                h = path_to_hash.get(img_path)
                try:
                    image = _fut.result()
                except Exception:
                    image = None
                if image:
                    batch_images.append(image)
                    batch_paths.append(img_path)
                else:
                    if h: self.db_cache.save_aesthetic_score(cache_key_img, h, 0.0, 0.0)
                    results.append((0.0, img_path, 0.0))

                if len(batch_images) >= self.batch_size or (not _futures and batch_images):
                    state.progress = _done / _total
                    try:
                        pixel_values = self.preprocessor(images=batch_images, return_tensors="pt").pixel_values.to(self.dtype).to(self.device)
                        with torch.inference_mode():
                            logits = self.model(pixel_values).logits.flatten().float().cpu().tolist()
                        aes_rows =[]
                        for score, p in zip(logits, batch_paths):
                            h_val = path_to_hash.get(p)
                            if h_val: aes_rows.append((h_val, score, score))
                            results.append((score, p, score))
                        self.db_cache.save_aesthetic_scores_batch(cache_key_img, aes_rows)
                    except Exception as e: state.add_log(f"Ошибка инференса: {e}")
                    batch_images, batch_paths =[],[]

        _meter_img.finish(cancelled=not state.is_processing)

        # --- ОБРАБОТКА ВИДЕО ---
        # Кадры видео тоже декодируются в фоновых потоках (окно = полбатча видео): GPU не ждёт PyAV.
        batch_images, batch_frame_counts, batch_paths = [], [],[]
        _vtotal = max(1, len(videos_to_process))
        _vdone = 0
        _meter_vid = _SpeedMeter(len(videos_to_process), "Эстетика (видео)", unit="видео")
        _vtodo = iter(videos_to_process)
        with concurrent.futures.ThreadPoolExecutor(max_workers=_DEC_WORKERS) as _pool:
            _futures = deque()
            def _refill():
                while len(_futures) < max(4, self.batch_size // 2) and state.is_processing:
                    try: _p = next(_vtodo)
                    except StopIteration: return
                    _futures.append((_p, _pool.submit(media_cache.get_video_frames, _p, self.max_dim, self.video_frames)))
            _refill()
            while _futures and state.is_processing:
                vid_path, _fut = _futures.popleft()
                _refill()
                _vdone += 1
                _meter_vid.tick()
                state.status_text = f"Подготовка видео: {Path(vid_path).name} ({_vdone}/{len(videos_to_process)})" + _meter_vid.suffix()
                h = path_to_hash.get(vid_path)
                try:
                    frames = _fut.result()
                except Exception:
                    frames = None
                if frames:
                    batch_images.extend(frames)
                    batch_paths.append(vid_path)
                    batch_frame_counts.append(len(frames))
                else:
                    if h: self.db_cache.save_aesthetic_score(cache_key_vid, h, 0.0, 0.0)
                    results.append((0.0, vid_path, 0.0))

                if len(batch_images) >= self.batch_size or (not _futures and batch_images):
                    state.progress = _vdone / _vtotal
                    try:
                        all_scores =[]
                        for k in range(0, len(batch_images), self.batch_size):
                            chunk = batch_images[k:k+self.batch_size]
                            pixel_values = self.preprocessor(images=chunk, return_tensors="pt").pixel_values.to(self.dtype).to(self.device)
                            with torch.inference_mode():
                                logits = self.model(pixel_values).logits.flatten().float().cpu().tolist()
                            all_scores.extend(logits)

                        idx = 0
                        aes_rows =[]
                        for path, count in zip(batch_paths, batch_frame_counts):
                            vid_scores = all_scores[idx : idx + count]
                            idx += count
                            if vid_scores:
                                avg_s = sum(vid_scores) / len(vid_scores)
                                max_s = max(vid_scores)
                                h_val = path_to_hash.get(path)
                                if h_val: aes_rows.append((h_val, avg_s, max_s))
                                results.append((avg_s, path, max_s))
                        self.db_cache.save_aesthetic_scores_batch(cache_key_vid, aes_rows)
                    except Exception as e: state.add_log(f"Ошибка инференса: {e}")
                    batch_images, batch_frame_counts, batch_paths = [], [],[]

        _meter_img.finish(cancelled=not state.is_processing)
        _meter_vid.finish(cancelled=not state.is_processing)

        results.sort(key=lambda x: x[0], reverse=True)
        return results

class NsfwEngine:
    def __init__(self, search_engine):
        self.se = search_engine
        self.db_cache = search_engine.db_cache
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = _cuda_fast_dtype() if self.device == "cuda" else torch.float32
        self.model = None
        self.processor = None
        self.current_model_name = None
        self.batch_size = 16
        self.max_dim = 512
        self.video_frames = 4
        self.quant_mode = "None"
        self.current_model_state = None

    def load_model(self, model_name):
        current_state = f"{model_name}_{self.quant_mode}"
        if self.model is None or self.current_model_state != current_state:
            self.unload()
            self.se._unload_rerank_model()
            state.add_log(f"Загрузка NSFW модели {model_name} на {self.device}...")
            
            local_dir = os.path.join(current_dir, "models", model_name.replace("/", "_"))
            if not os.path.exists(local_dir) or not os.listdir(local_dir):
                state.add_log(f"Скачивание модели {model_name}...")
                try:
                    snapshot_download(repo_id=model_name, local_dir=local_dir, local_dir_use_symlinks=False)
                except TypeError:
                    snapshot_download(repo_id=model_name, local_dir=local_dir)
                
                if any(s in model_name.lower() for s in ("strangerguardhf", "prithivmlmods")):
                    for item in os.listdir(local_dir):
                        if item.startswith("checkpoint-"):
                            chk_path = os.path.join(local_dir, item)
                            if os.path.isdir(chk_path):
                                try:
                                    shutil.rmtree(chk_path)
                                    state.add_log(f"Удален лишний чекпоинт: {item}")
                                except Exception as e:
                                    state.add_log(f"Не удалось удалить {item}: {e}")
            
            kwargs = {
                "torch_dtype": self.dtype,
            }
            if self.quant_mode != "None" and self.device == "cuda":
                kwargs["device_map"] = {"": self.device}
                try:
                    from transformers import BitsAndBytesConfig
                    if self.quant_mode == "8-bit":
                        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                    elif self.quant_mode == "4-bit":
                        kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_compute_dtype=self.dtype
                        )
                except ImportError:
                    state.add_log("⚠️ ОШИБКА: Для квантования установите пакеты: pip install bitsandbytes accelerate")

            self.processor = AutoImageProcessor.from_pretrained(local_dir)
            if "siglip" in model_name.lower():
                self.model = SiglipForImageClassification.from_pretrained(local_dir, **kwargs)
            else:
                self.model = AutoModelForImageClassification.from_pretrained(local_dir, **kwargs)
                
            if self.quant_mode == "None":
                self.model.to(self.dtype).to(self.device)
            self.model.eval()
            self.current_model_name = model_name
            self.current_model_state = current_state

    def unload(self):
        if self.model is not None:
            state.add_log(f"Выгрузка NSFW модели {self.current_model_name} из VRAM...")
            del self.model
            del self.processor
            self.model = None
            self.processor = None
            self.current_model_name = None
            self.current_model_state = None
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    def compute_danger(self, details):
        """ Высчитывает 'вероятность опасности', игнорируя нейтральные классы для любой модели """
        safe_labels = {'safe', 'sfw', 'normal', 'general', 'neutral', 'drawing', 'safe_content', 'anime picture', 'anime'}
        return sum(prob for lbl, prob in details.items() if lbl.lower() not in safe_labels)

    def evaluate_media(self, directory_path, model_name, allowed_exts, override_files=None):
        all_files = self.se._gather_files(directory_path, allowed_exts) if override_files is None else[f for f in override_files if f.lower().endswith(allowed_exts)]
        path_to_hash = self.db_cache.get_or_create_hashes(all_files)
        
        image_paths = [p for p in all_files if p.lower().endswith(SUPPORTED_IMAGES)]
        video_paths =[p for p in all_files if p.lower().endswith(SUPPORTED_VIDEOS)]
        
        state.add_log(f"Найдено для NSFW детектора: {len(image_paths)} изображений, {len(video_paths)} видео.")
        results =[]
        cache_key = f"{model_name}_{self.video_frames}"

        # Пакетная проверка кэша NSFW: два SELECT (фото/видео) вместо SELECT на каждый файл
        images_to_process, videos_to_process = [],[]
        _img_hashes = [path_to_hash[p] for p in image_paths if path_to_hash.get(p)]
        _vid_hashes = [path_to_hash[p] for p in video_paths if path_to_hash.get(p)]
        _cached_img = self.db_cache.get_nsfw_scores_batch(cache_key, _img_hashes) if _img_hashes else {}
        _cached_vid = self.db_cache.get_nsfw_scores_batch(cache_key, _vid_hashes) if _vid_hashes else {}
        for p in image_paths:
            h = path_to_hash.get(p)
            if not h: continue
            cached = _cached_img.get(h)
            if cached is not None:
                details_dict = json.loads(cached[2]) if cached[2] else {}
                results.append((cached[1], p, cached[0], details_dict))
            else: images_to_process.append(p)

        for p in video_paths:
            h = path_to_hash.get(p)
            if not h: continue
            cached = _cached_vid.get(h)
            if cached is not None:
                details_dict = json.loads(cached[2]) if cached[2] else {}
                results.append((cached[1], p, cached[0], details_dict))
            else: videos_to_process.append(p)
                
        if images_to_process or videos_to_process: self.load_model(model_name)
        else:
            results.sort(key=lambda x: x[0], reverse=True)
            return results

        # --- ИЗОБРАЖЕНИЯ ---
        # Декодирование в фоновых потоках (окно 2 батча): GPU не простаивает в ожидании диска/PIL.
        batch_images, batch_paths = [],[]
        _total = max(1, len(images_to_process))
        _done = 0
        _meter_img = _SpeedMeter(len(images_to_process), "NSFW (фото)")
        _todo = iter(images_to_process)
        with concurrent.futures.ThreadPoolExecutor(max_workers=_DEC_WORKERS) as _pool:
            _futures = deque()
            def _refill():
                while len(_futures) < self.batch_size * 2 and state.is_processing:
                    try: _p = next(_todo)
                    except StopIteration: return
                    _futures.append((_p, _pool.submit(media_cache.get_image, _p, self.max_dim)))
            _refill()
            while _futures and state.is_processing:
                img_path, _fut = _futures.popleft()
                _refill()
                _done += 1
                _meter_img.tick()
                state.status_text = f"NSFW Фото: {Path(img_path).name} ({_done}/{len(images_to_process)})" + _meter_img.suffix()
                h = path_to_hash.get(img_path)
                try:
                    image = _fut.result()
                except Exception:
                    image = None
                if image:
                    batch_images.append(image)
                    batch_paths.append(img_path)
                else:
                    if h: self.db_cache.save_nsfw_score(cache_key, h, "error", 0.0, {"error": 1.0})
                    results.append((0.0, img_path, "error", {"error": 1.0}))

                if len(batch_images) >= self.batch_size or (not _futures and batch_images):
                    state.progress = _done / _total
                    try:
                        inputs = self.processor(images=batch_images, return_tensors="pt")
                        inputs = {k: v.to(self.dtype).to(self.device) if v.is_floating_point() else v.to(self.device) for k, v in inputs.items()}
                        with torch.inference_mode():
                            logits = self.model(**inputs).logits
                        probs = torch.nn.functional.softmax(logits, dim=-1).cpu()

                        nsfw_rows =[]
                        for j, p in enumerate(batch_paths):
                            prob_dist = probs[j]
                            top_label = self.model.config.id2label[prob_dist.argmax(-1).item()]
                            details = {self.model.config.id2label[idx]: float(val) for idx, val in enumerate(prob_dist)}
                            danger = self.compute_danger(details)
                            h_val = path_to_hash.get(p)
                            if h_val: nsfw_rows.append((h_val, top_label, danger, details))
                            results.append((danger, p, top_label, details))
                        self.db_cache.save_nsfw_scores_batch(cache_key, nsfw_rows)
                    except Exception as e: state.add_log(f"Ошибка инференса: {e}")
                    batch_images, batch_paths = [],[]

        _meter_img.finish(cancelled=not state.is_processing)

        # --- ВИДЕО ---
        # Кадры видео декодируются в фоновых потоках (окно = полбатча видео).
        batch_images, batch_frame_counts, batch_paths = [], [],[]
        _vtotal = max(1, len(videos_to_process))
        _vdone = 0
        _meter_vid = _SpeedMeter(len(videos_to_process), "NSFW (видео)", unit="видео")
        _vtodo = iter(videos_to_process)
        with concurrent.futures.ThreadPoolExecutor(max_workers=_DEC_WORKERS) as _pool:
            _futures = deque()
            def _refill():
                while len(_futures) < max(4, self.batch_size // 2) and state.is_processing:
                    try: _p = next(_vtodo)
                    except StopIteration: return
                    _futures.append((_p, _pool.submit(media_cache.get_video_frames, _p, self.max_dim, self.video_frames)))
            _refill()
            while _futures and state.is_processing:
                vid_path, _fut = _futures.popleft()
                _refill()
                _vdone += 1
                _meter_vid.tick()
                state.status_text = f"NSFW Видео: {Path(vid_path).name} ({_vdone}/{len(videos_to_process)})" + _meter_vid.suffix()
                h = path_to_hash.get(vid_path)
                try:
                    frames = _fut.result()
                except Exception:
                    frames = None
                if frames:
                    batch_images.extend(frames)
                    batch_paths.append(vid_path)
                    batch_frame_counts.append(len(frames))
                else:
                    if h: self.db_cache.save_nsfw_score(cache_key, h, "error", 0.0, {"error": 1.0})
                    results.append((0.0, vid_path, "error", {"error": 1.0}))

                if len(batch_images) >= self.batch_size or (not _futures and batch_images):
                    state.progress = _vdone / _vtotal
                    try:
                        all_probs =[]
                        for k in range(0, len(batch_images), self.batch_size):
                            chunk = batch_images[k:k+self.batch_size]
                            inputs = self.processor(images=chunk, return_tensors="pt")
                            inputs = {k: v.to(self.dtype).to(self.device) if v.is_floating_point() else v.to(self.device) for k, v in inputs.items()}
                            with torch.inference_mode():
                                logits = self.model(**inputs).logits
                            all_probs.extend(torch.nn.functional.softmax(logits, dim=-1).cpu())

                        idx = 0
                        nsfw_rows =[]
                        for p, count in zip(batch_paths, batch_frame_counts):
                            vid_probs = torch.stack(all_probs[idx : idx + count])
                            idx += count
                            avg_probs = vid_probs.mean(dim=0)
                            top_label = self.model.config.id2label[avg_probs.argmax(-1).item()]
                            details = {self.model.config.id2label[k]: float(val) for k, val in enumerate(avg_probs)}
                            danger = self.compute_danger(details)

                            h_val = path_to_hash.get(p)
                            if h_val: nsfw_rows.append((h_val, top_label, danger, details))
                            results.append((danger, p, top_label, details))
                        self.db_cache.save_nsfw_scores_batch(cache_key, nsfw_rows)
                    except Exception as e: state.add_log(f"Ошибка инференса: {e}")
                    batch_images, batch_frame_counts, batch_paths = [], [],[]

        _meter_img.finish(cancelled=not state.is_processing)
        _meter_vid.finish(cancelled=not state.is_processing)

        results.sort(key=lambda x: x[0], reverse=True)
        return results

class FaceEngine:
    def __init__(self, search_engine):
        self.se = search_engine
        self.db_cache = search_engine.db_cache
        self.app = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.providers =['CUDAExecutionProvider', 'CPUExecutionProvider'] if self.device == "cuda" else['CPUExecutionProvider']
        self.batch_size = 16

    def load_model(self):
        global INSIGHTFACE_AVAILABLE
        if not INSIGHTFACE_AVAILABLE:
            raise Exception("InsightFace не установлен! Установите: pip install insightface onnxruntime-gpu")
            
        if self.app is None:
            self.se._unload_rerank_model()
            # Провайдеры — по установленной сборке onnxruntime, а не по флагу torch
            try:
                import onnxruntime as _rt
                self.providers = _ort_preferred_providers(_rt)
                if self.providers and self.providers[0] != 'CPUExecutionProvider':
                    self.device = "cuda"
            except Exception:
                pass
            _ort_setup_cuda_dlls()
            state.add_log(f"Загрузка InsightFace (buffalo_l) на {self.device}...")
            model_dir = os.path.join(current_dir, "models", "insightface")
            os.makedirs(model_dir, exist_ok=True)
            # Внимание: insightface сам создаст внутри подпапку models/buffalo_l
            self.app = FaceAnalysis(name='buffalo_l', root=model_dir, providers=self.providers)
            self.app.prepare(ctx_id=0 if self.device == "cuda" else -1, det_size=(640, 640))
            # Проверка факта: insightface мог МОЛЧА сесть на CPU (ORT без CUDA)
            try:
                _provs = []
                for _m in self.app.models.values():
                    if hasattr(_m, 'session') and getattr(_m, 'session', None) is not None:
                        _provs = _m.session.get_providers()
                        break
                if _provs and _provs[0] == 'CPUExecutionProvider':
                    _log_cpu_provider_warning("InsightFace (распознавание лиц)")
            except Exception:
                pass

    def unload(self):
        if self.app is not None:
            state.add_log(f"Выгрузка InsightFace из VRAM...")
            del self.app
            self.app = None
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

    def _prep_image_bgr(self, img_path):
        """Декодирование фото для InsightFace БЕЗ запуска детектора: PIL -> RGB -> BGR.
        Вынесено из extract_faces, чтобы конвейер готовил кадры в фоновых потоках."""
        try:
            # Читаем через PIL для обхода проблем с Unicode-путями (в отличие от cv2.imread)
            img = Image.open(img_path).convert('RGB')
            # Слегка уменьшаем гигантские фото, чтобы InsightFace не выпадал с ООМ
            img.thumbnail((1920, 1920))
            return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        except Exception:
            return None

    def _prep_face_input(self, file_path):
        """Декодирование входа детектора лиц: фото -> BGR-массив, видео -> BGR-кадр ~1 сек.
        Вызывается в фоновых потоках конвейера; детекция (GPU) идёт в основном потоке."""
        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext in SUPPORTED_IMAGES: return self._prep_image_bgr(file_path)
            if ext in SUPPORTED_VIDEOS:
                frames = media_cache.get_video_frames(file_path, 640, 1)
                if frames and len(frames) > 0:
                    return cv2.cvtColor(np.array(frames[0]), cv2.COLOR_RGB2BGR)
        except Exception:
            pass
        return None

    def extract_faces(self, img_path):
        try:
            img_bgr = self._prep_image_bgr(img_path)
            if img_bgr is None: return[]
            faces = self.app.get(img_bgr)
            return [f.embedding for f in faces]
        except Exception as e:
            state.add_log(f"Ошибка извлечения лиц {Path(img_path).name}: {e}")
            return[]

    def search_faces(self, ref_img_path, directory_path, allowed_exts, threshold, override_files=None):
        self.load_model()
        ref_embs = self.extract_faces(ref_img_path)
        if not ref_embs: raise Exception("На референсном фото (шаблоне) не найдено лиц!")
        
        ref_n = ref_embs[0] / np.linalg.norm(ref_embs[0])
        all_files = self.se._gather_files(directory_path, allowed_exts) if override_files is None else[f for f in override_files if f.lower().endswith(allowed_exts)]
        path_to_hash = self.db_cache.get_or_create_hashes(all_files)
        
        results, images_to_process =[],[]
        
        # Пакетная проверка кэша лиц: один SELECT на чанк вместо SELECT на каждый файл
        _all_hashes = [path_to_hash[p] for p in all_files if path_to_hash.get(p)]
        _cached_faces = self.db_cache.get_face_embeddings_batch(_all_hashes) if _all_hashes else {}
        for p in all_files:
            h = path_to_hash.get(p)
            if not h: continue
            if h not in _cached_faces:
                images_to_process.append(p)
            elif len(_cached_faces[h]) > 0:
                max_sim = max([np.dot(emb / np.linalg.norm(emb), ref_n) for emb in _cached_faces[h]], default=-1.0)
                if max_sim >= threshold: results.append((float(max_sim), p))
                
        if images_to_process:
            state.add_log(f"Извлечение лиц для {len(images_to_process)} новых файлов...")
            # Конвейер: декодирование файлов в фоновых потоках (окно 2 батча), детекция лиц
            # на GPU в основном потоке — GPU не простаивает в ожидании диска/PIL/PyAV.
            batch_db_data =[]
            _total = max(1, len(images_to_process))
            _done = 0
            _todo = iter(images_to_process)
            with concurrent.futures.ThreadPoolExecutor(max_workers=_DEC_WORKERS) as _pool:
                _futures = deque()
                def _refill():
                    while len(_futures) < self.batch_size * 2 and state.is_processing:
                        try: _p = next(_todo)
                        except StopIteration: return
                        _futures.append((_p, _pool.submit(self._prep_face_input, _p)))
                _refill()
                while _futures and state.is_processing:
                    path, _fut = _futures.popleft()
                    _refill()
                    _done += 1
                    state.progress = _done / _total
                    arr = None
                    try: arr = _fut.result()
                    except Exception: arr = None
                    embs =[]
                    if arr is not None:
                        try:
                            faces = self.app.get(arr)
                            embs = [f.embedding for f in faces]
                        except Exception:
                            embs =[]
                            
                    h_val = path_to_hash.get(path)
                    if h_val: batch_db_data.append((h_val, embs))
                    
                    if embs:
                        max_sim = max([np.dot(emb / np.linalg.norm(emb), ref_n) for emb in embs], default=-1.0)
                        if max_sim >= threshold: results.append((float(max_sim), path))
                            
                    if len(batch_db_data) >= self.batch_size or (not _futures and batch_db_data):
                        self.db_cache.save_face_embeddings_batch(batch_db_data)
                        batch_db_data =[]

        results.sort(key=lambda x: x[0], reverse=True)
        return results

    def build_cache(self, directory_path, allowed_exts, override_files=None):
        self.load_model()
        all_files = self.se._gather_files(directory_path, allowed_exts) if override_files is None else[f for f in override_files if f.lower().endswith(allowed_exts)]
        path_to_hash = self.db_cache.get_or_create_hashes(all_files)
        
        # Пакетная проверка кэша лиц вместо SELECT на каждый файл
        _all_hashes = [path_to_hash[p] for p in all_files if path_to_hash.get(p)]
        _cached_map = self.db_cache.get_face_embeddings_batch(_all_hashes) if _all_hashes else {}
        images_to_process =[p for p in all_files if path_to_hash.get(p) and path_to_hash[p] not in _cached_map]
        if not images_to_process: return
            
        state.add_log(f"Кэширование лиц для {len(images_to_process)} файлов...")
        # Конвейер: декодирование в фоновых потоках (окно 2 батча), детекция на GPU в основном.
        batch_db_data =[]
        _total = max(1, len(images_to_process))
        _done = 0
        _meter = _SpeedMeter(len(images_to_process), "Лица (InsightFace)")
        _todo = iter(images_to_process)
        with concurrent.futures.ThreadPoolExecutor(max_workers=_DEC_WORKERS) as _pool:
            _futures = deque()
            def _refill():
                while len(_futures) < self.batch_size * 2 and state.is_processing:
                    try: _p = next(_todo)
                    except StopIteration: return
                    _futures.append((_p, _pool.submit(self._prep_face_input, _p)))
            _refill()
            while _futures and state.is_processing:
                path, _fut = _futures.popleft()
                _refill()
                _done += 1
                _meter.tick()
                state.progress = _done / _total
                state.status_text = f"Лица: {Path(path).name} ({_done}/{_total})" + _meter.suffix()
                arr = None
                try: arr = _fut.result()
                except Exception: arr = None
                embs =[]
                if arr is not None:
                    try:
                        faces = self.app.get(arr)
                        embs =[f.embedding for f in faces]
                    except Exception:
                        embs =[]
                        
                h_val = path_to_hash.get(path)
                if h_val: batch_db_data.append((h_val, embs))
                
                if len(batch_db_data) >= self.batch_size or (not _futures and batch_db_data):
                    self.db_cache.save_face_embeddings_batch(batch_db_data)
                    batch_db_data =[]

        _meter.finish(cancelled=not state.is_processing)

# --- ДВИЖОК ТЕГИРОВАНИЯ DANBOORU ---
# --- ONNXRUNTIME: ЧЕСТНЫЙ ВЫБОР GPU-ПРОВАЙДЕРА ---
# GPU у onnxruntime НЕ зависит от torch: у ORT своя сборка (onnxruntime = CPU-only,
# onnxruntime-gpu = CUDA, onnxruntime-directml = DirectML). ORT при этом МОЛЧА садится
# на CPU, если запрошенный провайдер не поднялся — поэтому факт проверяем через
# session.get_providers() и сообщаем пользователю причину и способ исправления.

def _ort_setup_cuda_dlls():
    """Windows: регистрирует папки с CUDA/cuDNN DLL, чтобы onnxruntime-gpu их нашёл:
    1) torch/lib — DLL из поставки PyTorch с CUDA;
    2) site-packages/nvidia/<компонент>/bin|lib — DLL из pip-пакетов NVIDIA
       (nvidia-cublas-cu12, nvidia-cudnn-cu12, ...). Нужно, когда мажорная версия CUDA
       у ORT (обычно 12) отличается от версии PyTorch (например cu130): тогда torch/lib
       бесполезен, а DLL CUDA 12 ставятся отдельными pip-пакетами.
    Возвращает список зарегистрированных папок."""
    added = []
    if hasattr(os, 'add_dll_directory'):
        dirs = []
        try:
            _torch_lib = os.path.join(os.path.dirname(torch.__file__), 'lib')
            if os.path.isdir(_torch_lib):
                dirs.append(_torch_lib)
        except Exception:
            pass
        try:
            _sp = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
            _nv = os.path.join(_sp, 'nvidia')
            if os.path.isdir(_nv):
                for _comp in sorted(os.listdir(_nv)):
                    for _sub in ('bin', 'lib'):
                        _d = os.path.join(_nv, _comp, _sub)
                        if os.path.isdir(_d):
                            dirs.append(_d)
        except Exception:
            pass
        for _d in dirs:
            try:
                os.add_dll_directory(_d)
                added.append(_d)
            except Exception:
                pass
    return added

def _ort_preferred_providers(rt):
    """Провайдеры по тому, что реально собрано в установленном onnxruntime:
    CUDA -> DirectML -> CPU."""
    try:
        avail = list(rt.get_available_providers())
    except Exception:
        avail = []
    wanted = []
    if 'CUDAExecutionProvider' in avail: wanted.append('CUDAExecutionProvider')
    elif 'DmlExecutionProvider' in avail: wanted.append('DmlExecutionProvider')
    wanted.append('CPUExecutionProvider')
    return wanted

# Недостающая DLL -> pip-пакет, который её содержит (Windows-колёса есть у всех)
_CUDA12_DLL_HINT = [
    ('cublaslt64_13', 'torch==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130 (DLL CUDA 13 уже внутри PyTorch, папка torch/lib)'),
    ('cublas64_13', 'torch==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130 (DLL CUDA 13 уже внутри PyTorch, папка torch/lib)'),
    ('cudart64_13', 'torch==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130 (DLL CUDA 13 уже внутри PyTorch, папка torch/lib)'),
    ('cufft64_12', 'torch==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130 (DLL CUDA 13 уже внутри PyTorch, папка torch/lib)'),
    ('cublaslt64_12', 'nvidia-cublas-cu12'),
    ('cublas64_12', 'nvidia-cublas-cu12'),
    ('cudart64_12', 'nvidia-cuda-runtime-cu12'),
    ('nvrtc64', 'nvidia-cuda-nvrtc-cu12'),
    ('cudnn', 'nvidia-cudnn-cu12'),
    ('cufft', 'nvidia-cufft-cu12'),
    ('curand', 'nvidia-curand-cu12'),
    ('cusolver', 'nvidia-cusolver-cu12'),
    ('cusparse', 'nvidia-cusparse-cu12'),
    ('msvcp140', 'Microsoft Visual C++ Redistributable (aka.ms/vs/17/release/vc_redist.x64.exe)'),
    ('vcruntime140', 'Microsoft Visual C++ Redistributable (aka.ms/vs/17/release/vc_redist.x64.exe)'),
]

def _missing_dll_from_log(text):
    """Вытаскивает имя недостающей DLL из ошибки ORT вида:
    Error loading "...onnxruntime_providers_cuda.dll" which depends on
    "cublasLt64_12.dll" which is missing. (Error 126)"""
    try:
        import re
        m = re.search(r'depends on\s+"([A-Za-z0-9_\-]+\.dll)"', text or '')
        if not m:
            m = re.search(r'Could not (?:load|find)\s+"?([A-Za-z0-9_\-]+\.dll)', text or '')
        return m.group(1) if m else None
    except Exception:
        return None

def _dll_hint(dll):
    if not dll:
        return None
    _low = dll.lower()
    for _prefix, _pkg in _CUDA12_DLL_HINT:
        if _low.startswith(_prefix):
            return _pkg
    return None

def _capture_native_stderr(fn, out):
    """Выполняет fn(), перехватывая нативный stderr (ORT пишет ошибки загрузки DLL
    в std::cerr, минуя Python). Захваченный текст кладёт в out (список)."""
    if os.name != 'nt':
        try:
            r = fn()
            out.append('')
            return r
        except Exception:
            out.append('')
            raise
    import tempfile
    _tmp = tempfile.TemporaryFile(mode='w+b')
    _old = os.dup(2)
    try:
        os.dup2(_tmp.fileno(), 2)
        r = fn()
    finally:
        os.dup2(_old, 2)
        os.close(_old)
        _tmp.seek(0)
        out.append(_tmp.read().decode('utf-8', errors='replace'))
        _tmp.close()
    return r

def _log_cpu_provider_warning(what):
    state.add_log(f"⚠️ {what}: РАБОТАЕТ НА CPU — GPU-ускорения НЕТ!")
    state.add_log("   Вариант 1 (рекомендую): onnxruntime-gpu 1.30+ собран под CUDA 13 и берёт DLL из PyTorch — проверьте установку PyTorch cu130:")
    state.add_log("   pip install --force-reinstall torch==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130")
    state.add_log("   (программа сама находит DLL в папке torch/lib, PATH менять не нужно; после установки — полный перезапуск)")
    state.add_log("   Вариант 2 (если первый не помог): pip uninstall -y onnxruntime onnxruntime-gpu onnxruntime-directml && pip install onnxruntime-directml — GPU через DirectML, без CUDA DLL.")

def _log_cuda_dll_inventory():
    """При сбое GPU-провайдера: какие CUDA/cuDNN DLL реально видны (torch/lib и pip-NVIDIA)."""
    try:
        _found = []
        _tlib = os.path.join(os.path.dirname(torch.__file__), 'lib')
        if os.path.isdir(_tlib):
            _found += [f"torch/lib: {', '.join(sorted(f for f in os.listdir(_tlib) if any(k in f.lower() for k in ('cudart', 'cublas', 'cudnn', 'cufft')))[:6]) or 'нет CUDA DLL'}"]
        try:
            _nv = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__))), 'nvidia')
            if os.path.isdir(_nv):
                _nvdirs = sorted(c for c in os.listdir(_nv) if os.path.isdir(os.path.join(_nv, c, 'bin')) or os.path.isdir(os.path.join(_nv, c, 'lib')))
                if _nvdirs:
                    _found.append(f"pip nvidia: {_nvdirs}")
                else:
                    _found.append("pip nvidia: пакетов нет")
        except Exception:
            pass
        state.add_log("   " + " | ".join(_found))
    except Exception:
        pass

def _ort_create_session(rt, onnx_path, what):
    """Создаёт InferenceSession с ГАРАНТИРОВАННОЙ проверкой GPU.
    Сначала СТРОГАЯ сессия только с GPU-провайдером: если CUDA/cuDNN DLL не находятся,
    ORT в этом режиме падает с настоящей причиной (в мягком режиме он молча подменяет
    провайдер на CPU, и причину не узнать). Успех -> ✅ и сессия на GPU.
    Неудача -> имя недостающей DLL + pip-пакет + инструкции + CPU-фолбэк."""
    wanted = _ort_preferred_providers(rt)
    if len(wanted) == 1:
        # Сборка ORT только с CPU — создаём как есть, без предупреждений
        return rt.InferenceSession(onnx_path, providers=wanted)
    gpu_ep = wanted[0]
    _cap = []
    try:
        session = _capture_native_stderr(lambda: rt.InferenceSession(onnx_path, providers=[gpu_ep]), _cap)
    except Exception as _e:
        _native = _cap[0] if _cap else ''
        _dll = _missing_dll_from_log(_native) or _missing_dll_from_log(str(_e))
        state.add_log(f"⚠️ {what}: GPU-провайдер {gpu_ep} НЕ инициализировался!")
        if _dll:
            _pkg = _dll_hint(_dll)
            state.add_log(f"   Не найдена DLL: {_dll}" + (f"  ->  ставится пакетом: pip install {_pkg}" if _pkg else ""))
        else:
            state.add_log(f"   Причина от ORT: {(str(_e).strip() or _native.strip())[:300]}")
        _log_cuda_dll_inventory()
        _log_cpu_provider_warning(what)
        try:
            return rt.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        except Exception:
            raise
    if (session.get_providers() or [''])[0] != gpu_ep:
        # редкий случай: строгий режим всё равно тихо вернул CPU
        _log_cpu_provider_warning(what)
        return session
    state.add_log(f"✅ {what}: используется GPU ({gpu_ep})")
    return session

class TagEngine:
    def __init__(self, search_engine):
        self.se = search_engine
        self.db_cache = search_engine.db_cache
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.session = None
        self.tag_names =[]
        self.model_name = None
        self.target_size = 448
        self.batch_size = 16
        self.video_frames = 4
        self.max_cap = 2048  # кап разрешения для тегирования (0 = выкл): гигантские PNG/WebP жмутся reduce() до капа
        self.min_save_threshold = 0.1

    def load_model(self, model_repo):
        if self.model_name == model_repo and self.session is not None:
            return

        self.unload()
        self.se._unload_rerank_model()
        state.add_log(f"Загрузка Tag-модели {model_repo}...")
        
        try:
            import onnxruntime as rt
            import pandas as pd
            from huggingface_hub import hf_hub_download
        except ImportError:
            raise Exception("Установите зависимости: pip install onnxruntime-gpu pandas huggingface_hub")

        local_dir = os.path.join(current_dir, "models", model_repo.replace("/", "_"))
        os.makedirs(local_dir, exist_ok=True)

        # 1. Загрузка CSV тегов
        from huggingface_hub import list_repo_files, hf_hub_download
        
        # 1. Умный поиск файла тегов и ONNX модели
        csv_path = os.path.join(local_dir, "tags.csv")
        json_path = os.path.join(local_dir, "tags.json")
        txt_path = os.path.join(local_dir, "tags.txt")
        onnx_path = os.path.join(local_dir, "model.onnx")
        
        # Миграция со старых версий файлов
        old_csv = os.path.join(local_dir, "selected_tags.csv")
        if os.path.exists(old_csv) and not os.path.exists(csv_path): os.rename(old_csv, csv_path)
        old_json = os.path.join(local_dir, "tag_mapping.json")
        if os.path.exists(old_json) and not os.path.exists(json_path): os.rename(old_json, json_path)
        old_txt = os.path.join(local_dir, "top_tags.txt")
        if os.path.exists(old_txt) and not os.path.exists(txt_path): os.rename(old_txt, txt_path)

        repo_files =[]
        if not os.path.exists(onnx_path) or (not os.path.exists(csv_path) and not os.path.exists(json_path) and not os.path.exists(txt_path)):
            try:
                repo_files = list_repo_files(repo_id=model_repo)
            except Exception as e:
                raise Exception(f"Не удалось получить список файлов репозитория {model_repo}: {e}")

        # --- ЗАГРУЗКА ТЕГОВ ---
        if not os.path.exists(csv_path) and not os.path.exists(json_path) and not os.path.exists(txt_path):
            tag_filename = None
            # Приоритет 1: CSV файлы с 'tag' или 'class'
            for f in repo_files:
                if f.endswith('.csv') and ('tag' in f.lower() or 'class' in f.lower()):
                    tag_filename = f; break
            # Приоритет 2: JSON файлы с 'tag' или 'metadata'
            if not tag_filename:
                for f in repo_files:
                    if f.endswith('.json') and ('tag' in f.lower() or 'metadata' in f.lower()) and 'config' not in f.lower():
                        tag_filename = f; break
            # Приоритет 3: TXT файлы с 'tag' (для моделей вроде joytag)
            if not tag_filename:
                for f in repo_files:
                    if f.endswith('.txt') and 'tag' in f.lower():
                        tag_filename = f; break
                        
            if not tag_filename:
                raise Exception(f"Не удалось найти файл с тегами (.csv, .json или .txt) в репозитории {model_repo}")
                
            downloaded_path = hf_hub_download(repo_id=model_repo, filename=tag_filename, local_dir=local_dir)
            if downloaded_path.endswith('.csv'):
                os.rename(downloaded_path, csv_path)
            elif downloaded_path.endswith('.json'):
                os.rename(downloaded_path, json_path)
            elif downloaded_path.endswith('.txt'):
                os.rename(downloaded_path, txt_path)

        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            if 'name' in df.columns:
                self.tag_names = df['name'].fillna('unknown_tag').astype(str).tolist()
            else:
                self.tag_names = df.iloc[:, 0].fillna('unknown_tag').astype(str).tolist()
        elif os.path.exists(json_path):
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            extracted_names =[]
            
            def extract_from_list(lst):
                names =[]
                if len(lst) > 0 and isinstance(lst[0], dict):
                    if any(key in lst[0] for key in['id', 'tag_id', 'tag_index']):
                        max_id = max((int(item.get('id', item.get('tag_id', item.get('tag_index', -1)))) for item in lst if isinstance(item, dict) and str(item.get('id', item.get('tag_id', item.get('tag_index', '')))).lstrip('-').isdigit()), default=-1)
                        if max_id >= 0:
                            names = ['unknown_tag'] * (max_id + 1)
                            for item in lst:
                                if isinstance(item, dict):
                                    val = str(item.get('id', item.get('tag_id', item.get('tag_index', '-1'))))
                                    if val.lstrip('-').isdigit():
                                        idx = int(val)
                                        if idx >= 0: names[idx] = str(item.get('name', item.get('tag', str(item))))
                            return names
                    for item in lst:
                        if isinstance(item, dict):
                            names.append(str(item.get('name', item.get('tag', str(item)))))
                        else:
                            names.append(str(item))
                else:
                    names =[str(x) for x in lst]
                return names

            if isinstance(data, dict):
                # Уникальная структура для Camie-Tagger v2
                if "dataset_info" in data and isinstance(data["dataset_info"], dict):
                    mapping = data["dataset_info"].get("tag_mapping", {})
                    if isinstance(mapping, dict):
                        if "idx_to_tag" in mapping: data = mapping["idx_to_tag"]
                        elif "tag_to_idx" in mapping: data = mapping["tag_to_idx"]

                if isinstance(data, dict):
                    for key in["tags", "tag_names", "classes", "labels"]:
                        if key in data and isinstance(data[key], (list, dict)):
                            data = data[key]
                            break

            if isinstance(data, list):
                extracted_names = extract_from_list(data)
            elif isinstance(data, dict):
                keys_are_ints = all(str(k).isdigit() for k in data.keys() if k != "meta")
                if keys_are_ints:
                    int_keys =[int(k) for k in data.keys() if str(k).isdigit()]
                    if int_keys:
                        max_idx = max(int_keys)
                        extracted_names = ['unknown_tag'] * (max_idx + 1)
                        for k, v in data.items():
                            if not str(k).isdigit(): continue
                            idx = int(k)
                            if isinstance(v, dict):
                                extracted_names[idx] = str(v.get('name', v.get('tag', str(v))))
                            else:
                                extracted_names[idx] = str(v)
                else:
                    is_name_to_id = any(isinstance(v, int) or str(v).lstrip('-').isdigit() for v in data.values())
                    if is_name_to_id:
                        valid_pairs =[(int(v), str(k)) for k, v in data.items() if isinstance(v, (int, str)) and str(v).lstrip('-').isdigit()]
                        if valid_pairs:
                            max_idx = max(idx for idx, _ in valid_pairs)
                            extracted_names = ['unknown_tag'] * (max_idx + 1)
                            for idx, name in valid_pairs:
                                if idx >= 0: extracted_names[idx] = name
                    
                    if not extracted_names:
                        for k, v in data.items():
                            if isinstance(v, list) and len(v) > 50:
                                extracted_names = extract_from_list(v)
                                break
                            elif isinstance(v, dict) and len(v) > 50:
                                valid_vals =[int(val) for val in v.values() if isinstance(val, int) or str(val).lstrip('-').isdigit()]
                                if valid_vals:
                                    max_val = max(valid_vals)
                                    if max_val >= 0:
                                        extracted_names = ['unknown_tag'] * (max_val + 1)
                                        for tk, tv in v.items():
                                            if isinstance(tv, int) or str(tv).lstrip('-').isdigit():
                                                idx = int(tv)
                                                if idx >= 0: extracted_names[idx] = str(tk)
                                        break

            if extracted_names:
                self.tag_names = extracted_names
            else:
                self.tag_names =['unknown_tag'] * 100000
                state.add_log(f"⚠️ ОШИБКА ЧТЕНИЯ ТЕГОВ! Структура неизвестна. Первые 200 символов: {str(data)[:200]}")
        elif os.path.exists(txt_path):
            with open(txt_path, 'r', encoding='utf-8') as f:
                self.tag_names =[line.strip() for line in f if line.strip()]

        # --- ЗАГРУЗКА ONNX ---
        if not os.path.exists(onnx_path):
            onnx_filename = "model.onnx"
            if "model.onnx" not in repo_files:
                for f in repo_files:
                    if f.endswith(".onnx"):
                        onnx_filename = f; break
            try:
                downloaded_onnx = hf_hub_download(repo_id=model_repo, filename=onnx_filename, local_dir=local_dir)
                if downloaded_onnx != onnx_path:
                    os.rename(downloaded_onnx, onnx_path)
            except Exception:
                raise Exception(f"Не удалось скачать ONNX модель из репозитория {model_repo}")

        _ort_setup_cuda_dlls()
        self.session = _ort_create_session(rt, onnx_path, "Tag-модель")
        self.device = "cuda" if (self.session.get_providers() or [''])[0] != 'CPUExecutionProvider' else "cpu"
        self.model_name = model_repo

        # Динамическое определение размера входа (NCHW или NHWC)
        input_shape = self.session.get_inputs()[0].shape
        if len(input_shape) == 4:
            self.target_size = input_shape[2] if input_shape[1] == 3 else input_shape[1]
            if not isinstance(self.target_size, int): self.target_size = 448
        else:
            self.target_size = 448

    def unload(self):
        if self.session is not None:
            state.add_log(f"Выгрузка Tag-модели {self.model_name} из VRAM...")
            del self.session
            self.session = None
            self.model_name = None
            self.tag_names =[]
            gc.collect()

    def evaluate_media(self, directory_path, model_name, allowed_exts, override_files=None):
        all_files = self.se._gather_files(directory_path, allowed_exts) if override_files is None else[f for f in override_files if f.lower().endswith(allowed_exts)]
        image_paths =[p for p in all_files if p.lower().endswith(SUPPORTED_IMAGES)]
        video_paths =[p for p in all_files if p.lower().endswith(SUPPORTED_VIDEOS)]
        
        state.add_log(f"Найдено для тегирования: {len(image_paths)} фото, {len(video_paths)} видео.")
        cache_key = f"{model_name}_{self.video_frames}"
        
        path_to_hash = self.db_cache.get_or_create_hashes(all_files)
        
        # Пакетная проверка кэша тегов: один SELECT на чанк вместо SELECT на каждый файл
        _all_hashes = [path_to_hash[p] for p in all_files if path_to_hash.get(p)]
        _tags_cached = self.db_cache.get_tags_batch(cache_key, _all_hashes) if _all_hashes else {}
        images_to_process, videos_to_process = [],[]
        for p in image_paths:
            h = path_to_hash.get(p)
            if h and h not in _tags_cached: images_to_process.append(p)
        for p in video_paths:
            h = path_to_hash.get(p)
            if h and h not in _tags_cached: videos_to_process.append(p)

        if images_to_process or videos_to_process:
            self.load_model(model_name)
            state.add_log(f"⚙️ Теги: батч={self.batch_size}, кадры={self.video_frames}, кап={'выкл' if not self.max_cap else str(self.max_cap) + 'px'}, потоков декодера={_DEC_WORKERS}")
        else: return

        input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        is_nchw = (input_shape[1] == 3)

        # Препроцессинг (квадрат-паддинг + ресайз до входа модели + numpy) вынесен в
        # воркер-потоки вместе с декодированием: главный поток только стекает готовые
        # массивы и вызывает session.run. Раньше паддинг/ресайз/транспон выполнялись на
        # главном потоке между прогонами GPU — из-за этого видеокарта простаивала.
        def _prep_one(img):
            if img is None: return None
            try:
                max_dim = max(img.width, img.height)
                padded = Image.new('RGB', (max_dim, max_dim), (255, 255, 255))
                padded.paste(img, ((max_dim - img.width) // 2, (max_dim - img.height) // 2))
                padded = padded.resize((self.target_size, self.target_size), Image.Resampling.BICUBIC)
                arr = np.array(padded, dtype=np.float32)[:, :, ::-1]
                if is_nchw: arr = arr.transpose(2, 0, 1)
                return np.ascontiguousarray(arr)
            except Exception:
                return None

        def process_batch(arrs, paths):
            try:
                probs_batch = self.session.run(None, {input_name: np.stack(arrs)})[0]
                probs_batch = np.array(probs_batch, dtype=np.float32)
                if probs_batch.max() > 1.0 or probs_batch.min() < 0.0:
                    probs_batch = 1 / (1 + np.exp(-np.clip(probs_batch, -100, 100)))
                
                db_data =[]
                for j, p in enumerate(paths):
                    probs = probs_batch[j]
                    tags_dict = {str(tag): float(prob) for tag, prob in zip(self.tag_names, probs) if float(prob) >= self.min_save_threshold}
                    h_val = path_to_hash.get(p)
                    if h_val: db_data.append((cache_key, h_val, tags_dict))
                    
                self.db_cache.save_tags_batch(db_data)
            except Exception as e:
                state.add_log(f"⚠️ Ошибка инференса тегов: {e}")
                self.db_cache.save_tags_batch([(cache_key, path_to_hash.get(p), {}) for p in paths if path_to_hash.get(p)])

        # Обработка фото: декодирование + препроцессинг идут в фоновых потоках
        # (окно 3 батча готовых массивов), GPU не простаивает между батчами.
        batch_images, batch_paths = [],[]  # здесь готовые numpy-массивы (target_size x target_size)
        _total = max(1, len(images_to_process))
        _done_count = 0
        _meter_img = _SpeedMeter(len(images_to_process), "Теги (фото)")
        _todo = iter(images_to_process)
        with concurrent.futures.ThreadPoolExecutor(max_workers=_DEC_WORKERS) as _pool:
            _futures = deque()
            def _decode_prep(p):
                return _prep_one(media_cache.get_image(p, self.target_size, max_cap=self.max_cap))
            def _refill():
                # Окно 3 батча: подготовленный массив 448x448x3 float32 = 2.4 МБ на кадр,
                # окно = ~7 МБ * batch — RAM-безопасно, зато GPU получает батчи без пауз
                while len(_futures) < self.batch_size * 3 and state.is_processing:
                    try: _p = next(_todo)
                    except StopIteration: return
                    _futures.append((_p, _pool.submit(_decode_prep, _p)))
            _refill()
            while _futures and state.is_processing:
                img_path, _fut = _futures.popleft()
                _refill()
                _done_count += 1
                _meter_img.tick()
                state.status_text = f"Теги фото: {Path(img_path).name} ({_done_count}/{len(images_to_process)})" + _meter_img.suffix()
                try:
                    arr = _fut.result()
                except Exception:
                    arr = None
                if arr is not None:
                    batch_images.append(arr)
                    batch_paths.append(img_path)
                else:
                    if path_to_hash.get(img_path): self.db_cache.save_tags(cache_key, path_to_hash[img_path], {})

                if len(batch_images) >= self.batch_size or (not _futures and batch_images):
                    state.progress = _done_count / _total
                    process_batch(batch_images, batch_paths)
                    batch_images, batch_paths =[],[]

        _meter_img.finish(cancelled=not state.is_processing)

        # --- ОБРАБОТКА ВИДЕО ---
        # Извлечение кадров вынесено в фоновый поток (окно 2 видео): пока GPU считает
        # батч текущего файла, следующий уже декодируется. Раньше цикл был строго
        # последовательным — GPU простаивал всё время декодирования кадров.
        _meter_vid = _SpeedMeter(len(videos_to_process), "Теги (видео)", unit="видео")
        batch_images, batch_frame_counts, batch_paths = [], [],[]
        _vtodo = iter(videos_to_process)
        _vpool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        _vfutures = deque()
        def _vrefill():
            while len(_vfutures) < 2 and state.is_processing:
                try: _vp = next(_vtodo)
                except StopIteration: return
                _vfutures.append((_vp, _vpool.submit(media_cache.get_video_frames, _vp, self.target_size, self.video_frames, self.max_cap)))
        _vrefill()
        def _vid_stream():
            while _vfutures and state.is_processing:
                _vp, _vfut = _vfutures.popleft()
                _vrefill()
                yield _vp, _vfut
        for i, (vid_path, _vfut) in enumerate(_vid_stream()):
            _meter_vid.tick()
            state.status_text = f"Теги видео: {Path(vid_path).name} ({i+1}/{len(videos_to_process)})" + _meter_vid.suffix()
            
            try:
                frames = _vfut.result()
                if frames:
                    batch_images.extend(frames)
                    batch_paths.append(vid_path)
                    batch_frame_counts.append(len(frames))
                else:
                    state.add_log(f"⚠️ Ошибка: не удалось извлечь кадры из {Path(vid_path).name}")
                    h_val = path_to_hash.get(vid_path)
                    if h_val: self.db_cache.save_tags(cache_key, h_val, {})
            except Exception as e:
                state.add_log(f"⚠️ Ошибка загрузки видео {Path(vid_path).name}: {e}")
                h_val = path_to_hash.get(vid_path)
                if h_val: self.db_cache.save_tags(cache_key, h_val, {})

            if len(batch_images) >= self.batch_size or (not _vfutures and batch_images):
                state.progress = (i + 1) / max(1, len(videos_to_process))
                
                try:
                    all_probs =[]
                    for k in range(0, len(batch_images), self.batch_size):
                        chunk = batch_images[k:k+self.batch_size]
                        img_arrs =[]
                        for img in chunk:
                            arr = _prep_one(img)
                            if arr is None:
                                arr = np.zeros((3, self.target_size, self.target_size) if is_nchw else (self.target_size, self.target_size, 3), dtype=np.float32)
                            img_arrs.append(arr)
                        batch_inputs = np.stack(img_arrs)
                            
                        probs_chunk = self.session.run(None, {input_name: batch_inputs})[0]
                        probs_chunk = np.array(probs_chunk, dtype=np.float32)
                        if probs_chunk.max() > 1.0 or probs_chunk.min() < 0.0:
                            probs_chunk = 1 / (1 + np.exp(-np.clip(probs_chunk, -100, 100)))
                        all_probs.extend(probs_chunk)
                        
                    idx = 0
                    db_data =[]
                    for p, count in zip(batch_paths, batch_frame_counts):
                        vid_probs = np.stack(all_probs[idx : idx + count])
                        idx += count
                        max_probs = vid_probs.max(axis=0)
                        tags_dict = {str(tag): float(prob) for tag, prob in zip(self.tag_names, max_probs) if float(prob) >= self.min_save_threshold}
                        h_val = path_to_hash.get(p)
                        if h_val: db_data.append((cache_key, h_val, tags_dict))
                        
                    self.db_cache.save_tags_batch(db_data)
                except Exception as e: state.add_log(f"⚠️ Ошибка инференса тегов (видео): {e}")
                
                batch_images, batch_frame_counts, batch_paths = [], [],[]

        _meter_img.finish(cancelled=not state.is_processing)
        _meter_vid.finish(cancelled=not state.is_processing)
        _vpool.shutdown(wait=False)

class DuplicatesEngine:
    def __init__(self, search_engine):
        self.se = search_engine
        self.db_cache = search_engine.db_cache

    def _extract_video_frames_for_phash(self, path, mode):
        try:
            import av
            frames =[]
            with av.open(path) as container:
                stream = container.streams.video[0]
                try: stream.thread_type = "AUTO"
                except Exception: pass
                total_frames = stream.frames
                if not total_frames or total_frames <= 0:
                    total_frames = 100 # Фолбэк, если метаданные битые
                    
                if mode == '1 кадр (Самое начало 0%)': indices = [0]
                elif mode == '1 кадр (Середина 50%)': indices =[total_frames // 2]
                elif mode == '3 кадра (0%, 50%, 100%)': indices = [0, total_frames // 2, total_frames - 1]
                elif mode == '5 кадров (Равномерно)': indices =[int(i * (total_frames - 1) / 4) for i in range(5)]
                elif mode == '10 кадров (Равномерно)': indices =[int(i * (total_frames - 1) / 9) for i in range(10)]
                else: indices =[total_frames // 2]
                
                target_indices = sorted(list(set(indices)))
                target_idx = 0
                
                for i, frame in enumerate(container.decode(video=0)):
                    if target_idx < len(target_indices) and i == target_indices[target_idx]:
                        frames.append(frame.to_image().convert("RGB"))
                        target_idx += 1
                    if target_idx >= len(target_indices):
                        break
                        
            # Фолбэк, если видео оказалось короче и не выдало кадров
            if not frames and target_indices:
                with av.open(path) as container:
                    for frame in container.decode(video=0):
                        frames.append(frame.to_image().convert("RGB"))
                        break
            return frames
        except Exception as e:
            state.add_log(f"⚠️ Ошибка извлечения кадров (pHash) из {path}: {e}")
            return[]
        
    def find_exact(self, dir_paths, allowed_exts):
        files = self.se._gather_files(dir_paths, allowed_exts)
        path_to_hash = self.db_cache.get_or_create_hashes(files)
        
        hash_groups = defaultdict(list)
        for p, h in path_to_hash.items():
            hash_groups[h].append(p)
            
        results =[paths for h, paths in hash_groups.items() if len(paths) > 1]
        results.sort(key=lambda g: len(g), reverse=True)
        for g in results: g.sort()
        return results

    def find_similar(self, dir_paths, allowed_exts, threshold, video_frames_mode):
        files = self.se._gather_files(dir_paths, allowed_exts)
        path_to_hash = self.db_cache.get_or_create_hashes(files)
        
        c = self.db_cache.conn.cursor()
        hashes = list(set(path_to_hash.values()))
        
        phash_dict = {}
        chunk_size = 900
        for i in range(0, len(hashes), chunk_size):
            chunk = hashes[i:i+chunk_size]
            ph = ','.join(['?']*len(chunk))
            c.execute(f"SELECT hash, phash FROM phash_cache WHERE hash IN ({ph})", chunk)
            for row in c.fetchall(): phash_dict[row[0]] = row[1]
                
        missing_paths =[p for p in files if path_to_hash.get(p) not in phash_dict]
        if missing_paths:
            state.add_log(f"Вычисление pHash для {len(missing_paths)} новых файлов (включая видео)...")
            to_insert =[]
            last_update = time.time()
            _done_cnt = 0
            _meter_phash = _SpeedMeter(len(missing_paths), "pHash (дубликаты)")
            
            def _phash_image(p):
                # Только декодирование + phash (PIL/NumPy отпускают GIL) — безопасно гонять пулом
                try:
                    with Image.open(p) as img:
                        return str(imagehash.phash(img))
                except Exception:
                    return ""
            
            # Картинки — ПАРАЛЛЕЛЬНО (декодирование PIL в потоках, 3-5x быстрее на SSD)
            _img_missing = [p for p in missing_paths if os.path.splitext(p)[1].lower() in SUPPORTED_IMAGES]
            _img_missing_set = set(_img_missing)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, (os.cpu_count() or 4))) as _pool:
                _fmap = {_pool.submit(_phash_image, p): p for p in _img_missing}
                for _fut in concurrent.futures.as_completed(_fmap):
                    if not state.is_processing or self.se.cancel_flag: break
                    p = _fmap[_fut]
                    hashes_str = ""
                    try: hashes_str = _fut.result() or ""
                    except Exception: hashes_str = ""
                    if hashes_str:
                        h = path_to_hash[p]
                        phash_dict[h] = hashes_str
                        to_insert.append((h, hashes_str))
                    _done_cnt += 1
                    _meter_phash.tick()
                    if time.time() - last_update > 0.5:
                        state.progress = _done_cnt / max(1, len(missing_paths))
                        state.status_text = f"pHash: {_done_cnt}/{len(missing_paths)}" + _meter_phash.suffix()
                        last_update = time.time()
                        time.sleep(0.001)
            
            # Видео — последовательно (тяжёлое декодирование PyAV)
            for p in missing_paths:
                if p in _img_missing_set: continue
                if not state.is_processing or self.se.cancel_flag: break
                try:
                    frames = self._extract_video_frames_for_phash(p, video_frames_mode)
                    h_list =[str(imagehash.phash(f)) for f in frames]
                    hashes_str = ",".join(h_list) if h_list else ""
                    if hashes_str:
                        h = path_to_hash[p]
                        phash_dict[h] = hashes_str
                        to_insert.append((h, hashes_str))
                except Exception: pass
                _done_cnt += 1
                _meter_phash.tick()
                if time.time() - last_update > 0.5:
                    state.progress = _done_cnt / max(1, len(missing_paths))
                    state.status_text = f"pHash: {_done_cnt}/{len(missing_paths)}" + _meter_phash.suffix()
                    last_update = time.time()
                    time.sleep(0.001)
            
            if to_insert:
                c.executemany("INSERT OR REPLACE INTO phash_cache (hash, phash) VALUES (?, ?)", to_insert)
                self.db_cache.conn.commit()
            _meter_phash.finish(cancelled=not state.is_processing)
        
        state.add_log("Кластеризация дубликатов (Кросс-медиа пулинг)...")
        
        # Конвертируем HEX-строки в числа uint64 для молниеносных битовых операций
        hash_objs = {}
        for h, ph_str in phash_dict.items():
            if not ph_str: continue
            try:
                hash_objs[h] = [int(x, 16) for x in ph_str.split(',')]
            except Exception: pass
            
        parent = {h: h for h in hash_objs.keys()}
        def find(i):
            if parent[i] == i: return i
            parent[i] = find(parent[i])
            return parent[i]
        def union(i, j):
            root_i = find(i)
            root_j = find(j)
            if root_i != root_j: parent[root_i] = root_j
        
        hash_list = list(hash_objs.keys())
        total = len(hash_list)
        last_update = time.time()
        
        # МУЛЬТИИНДЕКСНОЕ ХЕШИРОВАНИЕ (Manku et al., точный алгоритм) + векторизация NumPy:
        # 64-битный pHash делится на (threshold+1) сегментов. Если два хеша отличаются
        # максимум threshold битами, минимум один сегмент у них ОБЯЗАН совпасть (принцип
        # Дирихле). Совпадения сегментов ищем бинпоиском по отсортированным numpy-массивам,
        # расстояние Хэмминга считаем векторно (XOR + popcount), и каждый союз в union-find
        # подкреплен реально проверенной парой. Результат ИДЕНТИЧЕН полному перебору O(N^2),
        # но занимает секунды вместо часов.
        thr = max(0, min(int(threshold), 63))
        n_chunks = thr + 1
        base_bits = 64 // n_chunks
        extra_bits = 64 % n_chunks
        chunk_shifts, chunk_masks = [], []
        _off = 0
        for _ci in range(n_chunks):
            _cb = base_bits + (1 if _ci < extra_bits else 0)
            chunk_shifts.append(_off)
            chunk_masks.append(((1 << _cb) - 1) << _off)
            _off += _cb
        
        # Плоский массив всех значений хешей + позиция владельца в owner_hashes
        owner_hashes = list(hash_objs.keys())
        all_vals, all_owner_pos = [], []
        for _pos, _h in enumerate(owner_hashes):
            for _v in hash_objs[_h]:
                all_vals.append(_v)
                all_owner_pos.append(_pos)
        vals_arr = np.array(all_vals, dtype=np.uint64)
        owners_arr = np.array(all_owner_pos, dtype=np.int64)
        
        # Для каждого сегмента: ключи сегментов, отсортированные вместе с исходными индексами
        sorted_keys_c, sorted_idx_c = {}, {}
        for _ci in range(n_chunks):
            _keys = (vals_arr & np.uint64(chunk_masks[_ci])) >> np.uint64(chunk_shifts[_ci])
            _order = np.argsort(_keys, kind='stable')
            sorted_keys_c[_ci] = _keys[_order]
            sorted_idx_c[_ci] = _order
        
        processed = 0
        for _pos, h1 in enumerate(owner_hashes):
            if self.se.cancel_flag: break
            root1 = find(h1)
            for v in hash_objs[h1]:
                v64 = np.uint64(v)
                for _ci in range(n_chunks):
                    _key = (v64 & np.uint64(chunk_masks[_ci])) >> np.uint64(chunk_shifts[_ci])
                    _sk = sorted_keys_c[_ci]
                    _lo = np.searchsorted(_sk, _key, side='left')
                    if _lo >= _sk.shape[0] or _sk[_lo] != _key: continue
                    _hi = np.searchsorted(_sk, _key, side='right')
                    _sel = sorted_idx_c[_ci][_lo:_hi]
                    # Векторная проверка Хэмминга прямо по совпавшему сегменту
                    _d = _popcount_u64(np.bitwise_xor(vals_arr[_sel], v64))
                    _matched = _sel[_d <= threshold]
                    for _p in _matched.tolist():
                        h2 = owner_hashes[owners_arr[_p]]
                        if h2 == h1: continue
                        if find(h2) == root1: continue
                        union(h1, h2)
                        root1 = find(h1)
                        
            processed += 1
            if time.time() - last_update > 0.5:
                state.progress = processed / max(1, total)
                last_update = time.time()
                time.sleep(0.002)
        
        groups = defaultdict(list)
        for p in files:
            h = path_to_hash.get(p)
            if h in hash_objs:
                root = find(h)
                groups[root].append(p)
                
        results = [paths for paths in groups.values() if len(paths) > 1]
        results.sort(key=lambda g: len(g), reverse=True)
        for g in results: g.sort()
        _meter_phash.finish(cancelled=not state.is_processing)
        return results

def _auto_eps_kdistance(X_fit):
    """Автоподбор eps для DBSCAN (min_samples=2) по k-distance кривой.

    Алгоритм:
    1) расстояние до 2-го соседа для всех точек, сортировка по убыванию;
    2) сглаживание скользящим окном (5% точек) — кривая шумная;
    3) eps = точка самого сильного излома (макс. 2-я производная), края кривой
       исключены (артефакты границ стабильно дают ложные изломы);
    4) защита от распада данных без кластерной структуры: eps не опускается ниже
       85-го перцентиля k-дистанций (иначе равномерная масса рассыпается на сотни
       микро-кластеров — лучше один крупный, пользователь увидит в логе);
    5) потолок — 98-й перцентиль и физический предел 1.5 (косинусная метрика [0..2])."""
    from sklearn.neighbors import NearestNeighbors
    _nn = NearestNeighbors(n_neighbors=3, metric='euclidean', algorithm='brute', n_jobs=-1)
    _nn.fit(X_fit)
    _dists, _ = _nn.kneighbors(X_fit)
    # k-distance для min_samples=2: расстояние до 2-го соседа (колонка 2, 0-й — сам файл)
    _kd = np.sort(_dists[:, 2])[::-1]
    _n = len(_kd)
    _w = max(5, _n // 20)
    _sm = np.convolve(_kd, np.ones(_w) / _w, mode='valid')
    if len(_sm) < 3:
        return float(np.clip(float(np.median(_kd)), 0.05, 1.5))
    _d2 = np.abs(np.diff(_sm, 2))
    _m = len(_d2)
    _lo = min(2, _m)
    _hi = max(_lo + 1, _m - 2)
    _idx = _lo + int(np.argmax(_d2[_lo:_hi]))
    _bend = float(_sm[_idx])
    if _idx / max(1, len(_sm) - 1) > 0.9:
        # Излом у самого хвоста — это артефакт плотного ядра, а не граница кластеров.
        # Страховка от распада данных без структуры: не опускаемся ниже 85-го перцентиля.
        _bend = max(_bend, float(np.percentile(_kd, 85)))
    _cap = float(np.percentile(_kd, 98))
    return float(np.clip(_bend, 0.05, min(1.5, max(_cap, 0.051))))

class ClusteringEngine:
    def __init__(self, search_engine):
        self.se = search_engine
        self.db_cache = search_engine.db_cache

    def build_clusters(self, dir_paths, allowed_exts, algo, n_clusters, eps, emb_model_name, emb_size, batch_size, video_frames, quant_mode, align_domains=True, eps_auto=False):
        if not SKLEARN_AVAILABLE:
            raise Exception("Установите библиотеку scikit-learn: pip install scikit-learn")

        files = self.se._gather_files(dir_paths, allowed_exts)
        self.last_meter = _SpeedMeter(len(files), "AI сортировка (эмбеддинги)", tab="Cluster")
        path_to_hash = self.db_cache.get_or_create_hashes(files)
        
        cache_key = emb_model_name if emb_size == 512 else f"{emb_model_name}_{emb_size}"
        
        c = self.db_cache.conn.cursor()
        hashes = list(set(path_to_hash.values()))
        
        state.add_log(f"Сбор нейросетевых признаков (эмбеддингов) из БД для {len(hashes)} файлов...")
        
        emb_dict = {}
        chunk_size = 900
        for i in range(0, len(hashes), chunk_size):
            chunk = hashes[i:i+chunk_size]
            ph = ','.join(['?']*len(chunk))
            c.execute(f"SELECT hash, features FROM emb_cache WHERE model=? AND hash IN ({ph})",[cache_key] + chunk)
            for row in c.fetchall():
                try:
                    decoded = decode_features_blob(row[1])
                    if decoded is not None: emb_dict[row[0]] = decoded.astype(np.float32, copy=False).flatten()
                except Exception as e: pass

        valid_paths =[]
        valid_embs = []
        missing_paths =[]
        
        for p in files:
            h = path_to_hash.get(p)
            if h in emb_dict:
                valid_paths.append(p)
                valid_embs.append(emb_dict[h])
            else:
                missing_paths.append(p)

        # Вычисление "на лету"
        if missing_paths:
            # Удаляем пути, которых уже нет на диске, чтобы избежать ошибок
            missing_paths = [p for p in missing_paths if os.path.exists(p)]
            
            if not missing_paths:
                state.add_log("Все отсутствующие файлы оказались удалены с диска, пропускаем...")
            else:
                state.add_log(f"Вычисление ИИ-векторов для {len(missing_paths)} новых файлов (On-the-fly)...")
                old_vf, old_es, old_qm = self.se.video_frames, self.se.emb_size, self.se.quant_mode
                self.se.video_frames, self.se.emb_size, self.se.quant_mode = video_frames, emb_size, quant_mode
                
                self.se.build_cache(dir_paths, emb_model_name, batch_size, allowed_exts, override_files=missing_paths)
                self.se.video_frames, self.se.emb_size, self.se.quant_mode = old_vf, old_es, old_qm
                
                if self.se.cancel_flag: raise Exception("Инференс отменен пользователем.")
                    
            # Перечитываем пути, которые успешно закэшировались
            for i in range(0, len(missing_paths), chunk_size):
                chunk_paths = missing_paths[i:i+chunk_size]
                chunk_hashes =[path_to_hash[p] for p in chunk_paths]
                self.last_meter.tick(len(chunk_paths))
                ph = ','.join(['?']*len(chunk_hashes))
                c.execute(f"SELECT hash, features FROM emb_cache WHERE model=? AND hash IN ({ph})",[cache_key] + chunk_hashes)
                for row in c.fetchall():
                    try:
                        decoded = decode_features_blob(row[1])
                        if decoded is not None: emb_dict[row[0]] = decoded.astype(np.float32, copy=False).flatten()
                    except Exception: pass
                        
            for p in missing_paths:
                h = path_to_hash.get(p)
                if h in emb_dict:
                    valid_paths.append(p)
                    valid_embs.append(emb_dict[h])

        if not valid_paths:
            raise Exception("Не удалось получить эмбеддинги для кластеризации. Возможно, файлы повреждены.")

        self.se._unload_embedding_model()
        self.se._unload_rerank_model()

        state.add_log(f"Найдено {len(valid_paths)} файлов. Обработка математического пространства...")
        
        X = np.array(valid_embs)
        X = normalize(X) # L2 Нормализация

        # МАГИЯ ЗДЕСЬ: Устранение "разрыва доменов" (Mean Centering)
        if align_domains:
            img_indices =[i for i, p in enumerate(valid_paths) if p.lower().endswith(SUPPORTED_IMAGES)]
            vid_indices =[i for i, p in enumerate(valid_paths) if p.lower().endswith(SUPPORTED_VIDEOS)]
            
            if len(img_indices) > 0 and len(vid_indices) > 0:
                state.add_log("Применение алгоритма слияния доменов (Коррекция разрыва Картинка ↔ Видео)...")
                mean_img = np.mean(X[img_indices], axis=0)
                mean_vid = np.mean(X[vid_indices], axis=0)
                # Сдвигаем векторы видео в центр векторов картинок
                X[vid_indices] += (mean_img - mean_vid)
                # Повторная нормализация после сдвига
                X = normalize(X)

        # --- ОПТИМИЗАЦИЯ КЛАСТЕРИЗАЦИИ (скорость) ---
        # Эмбеддинги обычно 512-768-мерные: KMeans стоит O(n*k*d) на итерацию, DBSCAN
        # O(n^2*d) — оба линейны по размерности d. PCA до 64 компонент сохраняет
        # кластерную структуру (это главные оси дисперсии), но ускоряет в 8-12 раз.
        # Векторы ре-нормализуются, поэтому масштаб расстояний (и eps для DBSCAN)
        # остаётся в привычном диапазоне [0..2].
        X_fit = X
        if X.shape[1] > 64 and X.shape[0] > 64:
            _n_comp = min(64, X.shape[0] - 1)
            state.add_log(f"Снижение размерности (PCA): {X.shape[1]} -> {_n_comp} компонент...")
            try:
                _pca_t0 = time.time()
                X_fit = PCA(n_components=_n_comp, svd_solver='randomized', random_state=42).fit_transform(X)
                X_fit = normalize(X_fit).astype(np.float32, copy=False)
                state.add_log(f"PCA завершен за {time.time() - _pca_t0:.1f} сек.")
            except Exception as _pe:
                state.add_log(f"⚠️ PCA не удался ({_pe}), кластеризация в исходной размерности.")
                X_fit = X

        state.add_log(f"Запуск алгоритма {algo}...")
        _cl_t0 = time.time()

        if algo == 'K-Means':
            n_c = min(n_clusters, len(X))
            model = KMeans(n_clusters=n_c, random_state=42, n_init='auto')
            labels = model.fit_predict(X_fit)
        else:
            # brute: прямое BLAS-вычисление расстояний; деревья (auto может выбрать
            # ball_tree) на многомерных эмбеддингах деградируют и работают МЕДЛЕННЕЕ перебора
            _eps_used = float(eps)
            if eps_auto and X_fit.shape[0] > 30:
                try:
                    _eps_used = _auto_eps_kdistance(X_fit)
                    state.add_log(f"Авто-eps: подобран eps={_eps_used:.3f} по k-distance кривой. Старый метод (ручная «Чувствительность») доступен — снимите галочку «Авто-eps».")
                except Exception as _ae:
                    state.add_log(f"⚠️ Авто-eps не удался ({_ae}), используется ручной eps={eps}")
                    _eps_used = float(eps)
            model = DBSCAN(eps=_eps_used, min_samples=2, metric='euclidean', algorithm='brute', n_jobs=-1)
            labels = model.fit_predict(X_fit)
            _n_found = len(set(labels) - {-1})
            _n_noise = int((labels == -1).sum())
            state.add_log(f"{algo} завершен за {time.time() - _cl_t0:.1f} сек. (eps={_eps_used:.3f}, кластеров: {_n_found}, шум: {_n_noise})")

        state.add_log("Кластеризация завершена. Генерация названий папок на основе тегов...")
        
        clusters = defaultdict(list)
        for p, lbl in zip(valid_paths, labels):
            clusters[lbl].append(p)

        tags_dict_global = {}
        for i in range(0, len(hashes), chunk_size):
            chunk = hashes[i:i+chunk_size]
            ph = ','.join(['?']*len(chunk))
            c.execute(f"SELECT hash, tags FROM tags_cache WHERE hash IN ({ph})", chunk)
            for row in c.fetchall():
                if row[1]: tags_dict_global[row[0]] = json.loads(row[1])

        # --- Информативные имена кластеров (TF-IDF вместо сырых частот) ---
        # Топ-3 по сумме вероятностей давал одинаковые имена всем кластерам: "1girl",
        # "rating:sensitive", "highres" есть почти в каждой аниме-подборке. Ранжируем
        # теги по distinctiveness = (доля файлов кластера с тегом) * IDF — тег должен
        # ОТЛИЧАТЬ этот кластер от остальных. Мета-теги (рейтинги, качество) исключены.
        _doc_freq = defaultdict(int)
        _total_tagged = 0
        for _td in tags_dict_global.values():
            _total_tagged += 1
            for t in _td:
                _doc_freq[t] += 1

        def _is_meta_tag(t):
            return str(t).lower().startswith(('rating:', 'score:', 'meta:', 'highres', 'absurdres',
                                              'masterpiece', 'very aesthetic', 'best quality', 'low quality',
                                              'worst quality', 'quality', 'commentary request', 'commentary',
                                              'monochrome', 'greyscale', 'bad id', 'bad twitter', 'legacy'))

        results =[]
        for lbl, paths in clusters.items():
            if lbl == -1:
                name = "Outliers_Noise"
            else:
                _n_tagged = 0
                tag_counts = defaultdict(int)
                for p in paths:
                    h = path_to_hash.get(p)
                    if h in tags_dict_global:
                        _n_tagged += 1
                        for t, prob in tags_dict_global[h].items():
                            if prob >= 0.35:
                                tag_counts[t] += 1

                top_tags =[]
                if _n_tagged > 0:
                    # Кандидаты: тег должен присутствовать минимум у трети файлов кластера
                    _min_cnt = max(2, int(_n_tagged * 0.34))
                    scored =[]
                    for t, cnt in tag_counts.items():
                        if cnt < _min_cnt or _is_meta_tag(t): continue
                        _idf = math.log(1.0 + (_total_tagged / max(1, _doc_freq.get(t, 0))))
                        scored.append((_idf * (cnt / _n_tagged), cnt, t))
                    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
                    top_tags = [t.replace(' ', '_').replace(':', '') for _, _, t in scored[:3]]
                    # Фолбэк: различающих тегов не нашлось — частые не-мета теги без IDF
                    if not top_tags:
                        _fb = sorted(((c, t) for t, c in tag_counts.items() if not _is_meta_tag(t)), reverse=True)
                        top_tags = [t.replace(' ', '_').replace(':', '') for _, t in _fb[:3]]
                name = f"Cluster_{lbl:03d}" + ("_" + "_".join(top_tags) if top_tags else "")
                # Имя уходит в имя папки — ограничиваем длину
                if len(name) > 90:
                    _parts = name.split('_')
                    while len(name) > 90 and len(_parts) > 4:
                        _parts.pop()
                        name = "_".join(_parts)

            results.append({"name": name, "paths": paths})

        self.last_meter.finish(cancelled=not state.is_processing)
        results.sort(key=lambda x: len(x["paths"]), reverse=True)
        return results
        
# ==========================================
# 4. СОСТОЯНИЕ И UI УТИЛИТЫ
# ==========================================
class AppState:
    def __init__(self):
        self.search_results =[]
        self.aesthetic_results =[]
        self.nsfw_results =[]
        self.face_results =[]
        self.tags_results =[]
        self.dupes_results =[]
        self.cluster_results =[]
        self.sel_cluster = {}
        self.cluster_page = 1
        self.cluster_base_dir = ""
        self.cluster_res_filter = 'Все'
        
        self.sel_search = {}
        self.sel_aes = {}
        self.sel_nsfw = {}
        self.sel_face = {}
        self.sel_tags = {}
        self.sel_dupes = {}
        
        self.search_page = 1
        self.aes_page = 1
        self.nsfw_page = 1
        self.face_page = 1
        self.tags_page = 1
        
        self.search_base_dir = ""
        self.aes_base_dir = ""
        self.nsfw_base_dir = ""
        self.face_base_dir = ""
        self.tags_base_dir = ""
        
        self.search_res_filter = 'Все'
        self.aes_res_filter = 'Все'
        self.nsfw_res_filter = 'Все'
        self.face_res_filter = 'Все'
        self.tags_res_filter = 'Все'

        # --- Вкладка «Датасеты»: кадры -> персонажи -> датасеты -> клипы ---
        self.characters_result = []      # кластеры из _api_characters_analyze
        self.sel_characters = {}         # str(cluster_id) -> bool
        self.chars_page = 1
        self.chars_project_dir = ""      # папка проекта (куда всё извлекается)
        self.chars_video = ""            # исходное видео
        self.chars_ffmpeg = ""
        self.chars_interval = 1.0        # интервал кадров, сек
        self.chars_range_start = ""      # диапазон обработки, сек ("" = с начала)
        self.chars_range_end = ""        # диапазон обработки, сек ("" = до конца)
        # Детекция персонажей (кэш всегда включён: faces.json/faces.npz в проекте)
        self.chars_eps = 0.5
        self.chars_min_samples = 2
        self.chars_det_thresh = 0.7
        self.chars_stride = 1            # детектировать каждый N-й кадр
        self.chars_ds_sort_similarity = True  # датасеты: кадры по сходству (лучший первый)
        # Клипы
        self.chars_clip_min_sec = 0.5    # минимальная длина отрезка, сек
        self.chars_clip_gap_sec = 2.0    # склеивать пропуски короче, сек
        self.chars_clip_pad_sec = 0.3    # паддинг до/после отрезка, сек
        self.chars_clip_max = 0          # максимум клипов на персонажа (0 = без лимита)
        # Auto-crop of characters (SAM 2.1 point prompts)
        self.crops_result = None         # последний автокроп (общее состояние API и UI)
        self.chars_crop_pad_pct = 5.0    # паддинг кропа, % от большей стороны маски SAM
        self.chars_crop_transparent = False  # PNG в RGBA: маска SAM как альфа-канал
        # Legacy-ключи старого вида вкладки (для миграции конфига)
        self.chars_base_dir = ""
        self.chars_crops_dir = ""
        self.chars_datasets_dir = ""
        self.chars_clips_dir = ""
        self.chars_project_input = None  # ссылка на поле «Папка проекта» (диалог)
        
        self.viewer_open = False
        self.viewer_items =[]
        self.viewer_index = 0
        
        self.is_processing = False
        self.progress = 0.0
        self.status_text = "Готов к работе"
        
        self.logs = deque(maxlen=500)
        self.full_log_history = deque(maxlen=5000)
        self.current_tab = 'Search'

        # Глобальные настройки
        self.nsfw_threshold = 0.45
        self.flatten_structure = False
        self.grid_columns = 4
        self.groups_per_page = 5

        self.filter_min_res = 0
        self.filter_max_res = 10000
        self.filter_min_size = 0.0
        self.filter_max_size = 10000.0
        self.filter_orientation = 'Любая'

        # Performance flags (see config.json handling)
        # fast_group_cards: dupes tab renders each group as one raw-HTML card strip
        # with delegated events instead of per-card NiceGUI elements.
        self.fast_group_cards = True
        # One-time CSS injected into <head> for the fast dupes card strips
        # (ui.html injects its <style> on first mount, i.e. after page load).
        self._fast_dupes_css_done = False
        # --- Runtime state for the fast grouped renderer (page-local) ---
        # Used by BOTH fast tabs (Дубликаты и AI Сортировка): each group renders
        # as one raw-HTML strip with delegated events instead of per-card
        # NiceGUI elements.
        self.dupes_strips = {}          # group_idx -> {'group','state','render',...}
        self.dupes_page_groups = []     # paths of groups RENDERED on the current page
        self.dupes_rendered_sel = {}    # path -> checkbox state as rendered in DOM
        self.cluster_strips = {}        # same structure as dupes_strips (AI Сортировка)
        self.cluster_page_groups = []   # paths of cluster groups on the current page
        # NiceGUI client of the current page (set in index_page): js_events
        # coroutines have an empty slot stack, so ui.run_javascript/ui.notify
        # must be routed through this captured client instead.
        self.page_client = None

    def add_log(self, msg):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line)
        self.logs.append(line)
        self.full_log_history.append(line)

state = AppState()


def safe_notify(cli, message: str, type: str = 'info', **kwargs) -> None:
    """Уведомление, безопасное из ЛЮБОГО контекста (NiceGUI 3.15/3.16).

    Два вида крэша групповых действий 'Копировать/Переместить/Удалить':
      1) cli.notify(...): у nicegui.Client НЕТ метода notify -> AttributeError;
      2) ui.notify(...) в задаче, созданной background_tasks.create() без
         контекста (параметр context= появился только в 3.18): слот-стек пуст ->
         'The current slot cannot be determined...' и операция обрывается ДО
         файловых операций.
    Если передан Client — временно входим в его слот-контекст (`with cli:`,
    тот же приём, что в headless-harness). Если передан сам модуль ui или
    контекст недоступен/клиент отключён — уведомление просто пропускается:
    сбой уведомления никогда не должен прерывать саму операцию.
    """
    try:
        if cli is None or cli is ui:
            ui.notify(message, type=type, **kwargs)  # контекст уже есть (обработчик события)
            return
        if getattr(cli, 'is_deleted', False) or not getattr(cli, 'has_socket_connection', False):
            return  # клиент отключился — показывать некому
        with cli:
            ui.notify(message, type=type, **kwargs)
    except Exception:
        pass


def _spawn(coro):
    """Schedule a coroutine or an already-created asyncio.Task.

    NiceGUI awaits only the VALUE returned by a handler: `lambda: (cond,
    async_fn())` builds a tuple and discards the coroutine created for
    async_fn -> 'coroutine was never awaited' and the action never runs
    (this is why the dupes page arrows did nothing). Schedule it instead.

    Контекст слота: в NiceGUI 3.15/3.16 background_tasks.create() не умеет
    `context=` (появился в 3.18), поэтому порождённая задача стартовала с
    ПУСТЫМ слот-стеком — первый же ui.notify / await ui.run_javascript внутри
    падал с 'The current slot cannot be determined...' и молча убивал всё
    действие (групповые Копировать/Переместить/Удалить). Мы захватываем
    клиента в момент спавна — _spawn вызывается из обработчика события, где
    слот-стек ещё жив — и исполняем корутину внутри `with client:`, как это
    делает headless-harness. Для задач, где клиента определить нельзя,
    поведение прежнее (голый create).
    """
    if isinstance(coro, asyncio.Task):  # e.g. asyncio.create_task(...) in lambdas
        return coro
    if isinstance(coro, AwaitableResponse):
        # ui.run_javascript()/element.run_method() возвращают AwaitableResponse,
        # который УЖЕ при создании планирует собственный fire_and_forget-таск.
        # Заворачивать его в нашу отложенную задачу нельзя: внутренний _fire()
        # успевает отработать раньше await -> RuntimeError 'AwaitableResponse
        # must be awaited immediately after creation or not at all'. Оставляем
        # как есть — await/самозапуск отработает штатно.
        return background_tasks.create(coro)
    cli = None
    try:
        cli = context.client  # жив, пока caller — обработчик события
    except Exception:
        cli = getattr(state, 'page_client', None)
    if cli is not None and not getattr(cli, 'is_deleted', False) \
            and getattr(cli, 'has_socket_connection', False):
        async def _run_in_client_context():
            with cli:
                return await coro
        return background_tasks.create(_run_in_client_context())
    return background_tasks.create(coro)


def _fire_js(js):
    """Fire-and-forget run_javascript from a sync lambda (scroll-to-top etc.).

    ui.run_javascript() возвращает AwaitableResponse, который при создании сам
    планирует отправку JS (fire_and_forget). Возвращать его наружу нельзя:
    NiceGUI-обработчик увидит awaitable и попробует await-нуть — гонка с уже
    отработавшим _fire() даёт RuntimeError. Поэтому просто вызываем и
    игнорируем ответ.
    """
    ui.run_javascript(js)


# Set by index_page to its page-local dupes_gallery_ui refreshable; headless
# tests/harnesses re-render the gallery without introspecting page closures.
_dupes_gallery_ref = None
_cluster_gallery_ref = None


# js_events payload sanity: NiceGUI delivers the client's single emit argument
# as e.args (dict). An optional debug hook (harness / debugging) observes the
# raw wire format without changing behavior. Read lazily so tests can set the
# env var after this module was imported.
def _fast_log_evt(name, arg):
    logpath = os.environ.get('MM_DEBUG_JS_LOG', '')
    if logpath:
        try:
            with open(logpath, 'a', encoding='utf-8') as _f:
                _f.write(f'{name}: {type(arg).__name__} {str(arg)[:160]}\n')
        except OSError:
            pass

search_engine = SearchEngine(
    log_callback=lambda m: state.add_log(m),
    progress_callback=lambda p, m: setattr(state, 'status_text', m) or setattr(state, 'progress', p)
)
aesthetic_engine = AestheticEngine(search_engine)
nsfw_engine = NsfwEngine(search_engine)
face_engine = FaceEngine(search_engine)
tag_engine = TagEngine(search_engine)
dupes_engine = DuplicatesEngine(search_engine)
cluster_engine = ClusteringEngine(search_engine)

def _fast_registries(tab):
    """Strip registry / rendered page paths / selection dict of a fast tab."""
    if tab == 'cluster':
        return state.cluster_strips, state.cluster_page_groups, state.sel_cluster
    return state.dupes_strips, state.dupes_page_groups, state.sel_dupes


def fast_visible_paths(tab, gid):
    """Paths currently rendered by the fast strip (tab, gid) — player context.
    Groups have no inner pagination anymore: an expanded strip shows ALL its
    cards, collapsed — the first collapsed_cap ones."""
    strips, page_groups, _sel = _fast_registries(tab)
    strip = strips.get(gid)
    if not strip:
        return page_groups[gid] if gid < len(page_groups) else []
    return strip['group']


def dupes_visible_paths(gid):
    """Back-compat wrapper: visible paths of a fast dupes strip."""
    return fast_visible_paths('dupes', gid)


def fast_soft_render(tab, gids):
    """Re-render only strips whose selection changed since last render (cheap
    HTML string swap). DOM checkboxes always end up matching the tab's sel dict.
    NOTE: the fast group-header buttons re-render their own strip synchronously
    and keep the rendered-sel map in sync, so no JS soft-render roundtrip here."""
    strips, page_groups, sel = _fast_registries(tab)
    if not strips:
        return False
    rendered = getattr(state, 'dupes_rendered_sel', {})
    for gi in gids:
        strip = strips.get(gi)
        if not strip:
            continue
        if any(bool(sel.get(p, False)) != rendered.get(p) for p in strip['group']):
            strip['render']()
    state.dupes_rendered_sel = {p: bool(sel.get(p, False))
                                for g in page_groups for p in g}
    return True


def dupes_soft_render(gids):
    """Back-compat wrapper: soft-render fast dupes strips."""
    return fast_soft_render('dupes', gids)


# ==========================================
# БЫСТРАЯ ЛЕНТА ГРУППЫ (общая для вкладок «Дубликаты» и «AI Сортировка»)
# Шапка группы — нативные NiceGUI-элементы (тот же стиль, что у классического
# рендера), лента миниатюр — цельный HTML-блок (один ui.html): 1 websocket-
# сообщение на группу вместо десятков серверных элементов на карточку.
# События ленты (чекбоксы/открытие/папка/контекстное меню/чип «ещё N»)
# делегируются на уровне документа (см. FAST_DUPES_JS) и приходят в ui.on
# обработчики страницы; состояние группы живёт в её замыкании.
# ==========================================
def fast_render_group_card(tab, group_idx, group_obj, info_map, *,
                           collapsed_cap, start_expanded=True):
    """Render one group as a NATIVE NiceGUI header + one raw-HTML thumbnail
    strip and register it in the tab's strip registry. Must be called inside a
    NiceGUI slot context.

    group_obj: {'name': str, 'paths': [..], 'ref': original results dict}
    info_map:  {path: (size_mb, w, h)} — batched per page (one SQL query).
    """
    strips, _page_groups, sel = _fast_registries(tab)
    group = group_obj["paths"]
    # Акценты шапки совпадают с классическим рендером вкладки:
    # «Дубликаты» — оранжевые, «AI Сортировка» — фиолетовые.
    accent_txt = 'orange-400' if tab == 'dupes' else 'purple-400'
    accent_btn = 'orange' if tab == 'dupes' else 'purple'
    folder_ico = 'folder_copy' if tab == 'dupes' else 'folder'

    fast_state = {'expanded': start_expanded}

    def fast_card_html(path):
        info = info_map.get(path)
        size_str = f"{info[0]:.2f} MB" if info and info[0] else "N/A"
        res_str = f"{info[1]}x{info[2]}" if info and info[1] else "N/A"
        checked = ' checked' if sel.get(path, False) else ''
        badge = ('<div class="dupe-video-badge">▶ ВИДЕО</div>'
                 if path.lower().endswith(SUPPORTED_VIDEOS) else '')
        return (
            '<div class="dupe-card" data-path="' + _html.escape(path, quote=True) + '" title="'
            + _html.escape(path, quote=True) + '">'
            '<div class="dupe-ckbox-wrap"><input type="checkbox" class="dupe-ckbox"' + checked + '></div>'
            + badge
            + '<img class="dupe-thumb" loading="lazy" src="/thumb/'
            + urllib.parse.quote(path) + '">'
            + '<div class="dupe-meta">'
            + '<div class="dupe-meta-row"><span class="dupe-res">'
            + _html.escape(res_str)
            + '</span><button type="button" class="dupe-folder-btn" aria-label="Открыть папку">\U0001F4C1</button></div>'
            '<div class="dupe-size">' + _html.escape(size_str) + '</div>'
            '<div class="dupe-name">'
            + _html.escape(os.path.basename(path))
            + '</div></div></div>')

    def fast_build_html():
        collapsed = not fast_state['expanded']
        parts = ['<div class="dupe-strip" data-tab="' + tab + '" data-gid="' + str(group_idx) + '"'
                 ' data-collapsed="' + ('1' if collapsed else '0') + '">']
        # Только лента миниатюр: шапка группы — нативные NiceGUI-элементы выше
        # (стилизуется самим приложением, как в классическом рендере).
        parts.append('<div class="dupe-strip-cards">')
        if collapsed:
            # СВЕРНУТО = ОДНА строка карточек с горизонтальной прокруткой
            # (поведение классического рендера) + чип «ещё N» в её конце.
            for path in group[:collapsed_cap]:
                parts.append(fast_card_html(path))
            hidden = len(group) - collapsed_cap
            if hidden > 0:
                parts.append(
                    '<div class="dupe-more-card" data-gid="' + str(group_idx) + '" title="Развернуть группу">'
                    '<i class="material-icons q-icon dupe-more-ico">more_horiz</i>'
                    '<span class="dupe-more-label">+ ещё ' + str(hidden) + ' шт.</span>'
                    '<span class="dupe-more-hint">Нажмите, чтобы развернуть</span></div>')
        else:
            # РАЗВЕРНУТО = ВСЕ карточки группы: постраничность внутри групп
            # убрана (решение пользователя) — лента просто выводит весь список.
            for path in group:
                parts.append(fast_card_html(path))
        parts.append('</div>')
        return ''.join(parts)

    def fast_render():
        # Content swap on the existing ui.html element (auto-propagates to the
        # client). Do NOT recreate a child ui.html: NiceGUI rejects <script>
        # content in ui.html and a re-added identical string may skip update.
        strip_el.content = fast_build_html()

    def fast_on_group_action(act):
        # act: 'all'/'none'/'invert' — выделить/снять/инвертировать СВОЮ группу.
        # Живёт в замыкании группы: всегда правильный список путей, независимо
        # от того, какая страница групп сейчас открыта.
        val = {'all': True, 'none': False}.get(act)
        for p in group:
            if val is None:  # invert
                sel[p] = not sel.get(p, False)
            else:
                sel[p] = val
        fast_render()
        state.dupes_rendered_sel.update(
            {p: bool(sel.get(p, False)) for p in group})

    def fast_on_name(value):
        name = str(value or '').strip()
        if name:
            # Обновляем и отфильтрованную копию (её использует re-render ленты),
            # и исходный словарь результатов (backend contract).
            group_obj["name"] = name
            group_obj["ref"].update({"name": name})

    def fast_toggle():
        # Нативная кнопка «Свернуть/Развернуть» в шапке (как в классическом
        # рендере): меняет состояние и перерисовывает ТОЛЬКО ленту группы.
        fast_state['expanded'] = not fast_state['expanded']
        btn = _hdr_buttons['toggle']
        btn.text = 'Свернуть' if fast_state['expanded'] else 'Развернуть'
        btn._props['color'] = accent_btn if fast_state['expanded'] else 'gray'
        btn.update()
        fast_render()

    # Шапка — нативные NiceGUI-элементы (тот же вид, что у классического
    # рендера обеих вкладок: иконка папки, акцентное поле имени, outline-кнопки),
    # лента миниатюр — один ui.html (1 websocket-сообщение на группу).
    # ОБА блока создаются ВНУТРИ ui.card: раньше ui.html создавался вне карточки
    # и под группой рисовалась «серая линия» — пустая карточка с рамкой.
    _hdr_buttons = {}
    with ui.card().classes('w-full bg-gray-800 border border-gray-700 p-2 mb-4'):
        with ui.row().classes('w-full justify-between items-center px-2 mb-2 flex-nowrap'):
            with ui.row().classes('gap-2 items-center flex-1 min-w-0'):
                ui.icon(folder_ico, color=accent_txt, size='sm')
                name_input = ui.input(
                    value=group_obj["name"],
                    on_change=lambda e: fast_on_name(e.value),
                ).classes('flex-1').props(
                    f'dense borderless input-class="text-{accent_txt} font-bold text-lg"')
                ui.label(f"(Файлов: {len(group)})").classes(
                    f'font-bold text-{accent_txt} whitespace-nowrap')
            with ui.row().classes('gap-2 items-center shrink-0'):
                _hdr_buttons['all'] = ui.button(
                    'Выделить', on_click=lambda: fast_on_group_action('all')).props('outline size=sm color=green')
                _hdr_buttons['none'] = ui.button(
                    'Снять', on_click=lambda: fast_on_group_action('none')).props('outline size=sm color=red')
                _hdr_buttons['invert'] = ui.button(
                    'Инверт.', on_click=lambda: fast_on_group_action('invert')).props(
                    'outline size=sm color=blue').tooltip('Инвертировать выделение')
                _hdr_buttons['toggle'] = ui.button(
                    'Свернуть' if fast_state['expanded'] else 'Развернуть',
                    on_click=lambda: fast_toggle()).props(
                    f'size=sm color={accent_btn if fast_state["expanded"] else "gray"}')
        strip_el = ui.html(fast_build_html(), sanitize=False).classes('w-full')

    strips[group_idx] = {
        'group': group, 'group_ref': group_obj['ref'], 'state': fast_state,
        'render': fast_render,
        'action_cb': fast_on_group_action, 'name_cb': fast_on_name,
        'toggle_cb': fast_toggle, 'buttons': _hdr_buttons,
        'name_input': name_input}
    return strips[group_idx]


async def _handle_shift_click_impl(e, idx, path, tab, custom_paths=None):
    """Shift-range selection on a gallery checkbox (module level: shared by the
    page-closure handlers AND the fast dupes strip bridge events)."""
    is_shift = isinstance(e.args, dict) and e.args.get('shiftKey', False)
    await asyncio.sleep(0.05)

    sel_dict = getattr(state, f"sel_{tab}")

    # Если передали кастомный список (для вкладок со сложной структурой вроде dupes)
    if custom_paths is not None:
        all_p = list(custom_paths)
    elif tab in ('dupes', 'cluster'):
        all_p = [p for g in getattr(state, f'{tab}_results') for p in g['paths']]
    else:
        all_p = [i[1] for i in getattr(state, f'{tab}_results')]

    last_idx = getattr(state, f'last_clicked_{tab}', None)

    if not is_shift:
        # Plain click: the DOM already flipped the box; mirror it into the
        # server dict (source of truth for delete/copy/auto-select). Without
        # this toggle, fast-strip clicks never reached state.sel_dupes.
        sel_dict[path] = not sel_dict.get(path, False)
        setattr(state, f'last_clicked_{tab}', idx)
    else:
        if last_idx is not None and last_idx < len(all_p) and idx < len(all_p):
            start = min(idx, last_idx)
            end = max(idx, last_idx)
            target_val = sel_dict.get(path, True)
            for i in range(start, end + 1):
                sel_dict[all_p[i]] = target_val


def _dupes_shift_click(e, idx, path, tab, custom_paths=None):
    """Server-side checkbox click for the FAST dupes strips (module level).

    The page-closure handle_shift_click is a LOCAL function of index_page and
    does not exist in this module's globals — fast-path callers (strip check
    events) must not reference it by the bare name (NameError).
    """
    return _spawn(_handle_shift_click_impl(e, idx, path, tab, custom_paths))


async def handle_fast_strip_check(tab, gid, path, shift, val=None):
    """Checkbox interaction from a fast strip card (server dict stays the source
    of truth). Works for both fast tabs (dupes и cluster).

    val: post-click checkbox state mirrored from the DOM (click flow, NiceGUI
    3.x: the click event carries shiftKey; the change event does not). When the
    browser supplies val, the server applies EXACTLY that state — no toggle,
    no ordering hazards. val=None keeps the legacy toggle flow (harness/old).
    """
    strips, page_groups, sel = _fast_registries(tab)
    strip = strips.get(gid)
    group = strip['group'] if strip is not None else (
        page_groups[gid] if gid < len(page_groups) else None)
    if group is not None and path in group:
        vis = fast_visible_paths(tab, gid)
        if path not in vis:
            # Stale DOM (card removed / paged away between mount and click):
            # plain toggle, never index() a missing path.
            sel[path] = bool(val) if val is not None else not sel.get(path, False)
            return
        idx = vis.index(path)
        if val is not None:
            # Browser flow: the DOM checkbox will show exactly `val` after the
            # click default action — mirror it, and fill the shift-range with
            # the same target (Windows-style range selection).
            sel[path] = bool(val)
            last_idx = getattr(state, f'last_clicked_{tab}', None)
            if shift and last_idx is not None and last_idx < len(vis):
                for i in range(min(idx, last_idx), max(idx, last_idx) + 1):
                    sel[vis[i]] = bool(val)
            setattr(state, f'last_clicked_{tab}', idx)
        else:
            # NO sleep here: this runs inline inside a js_events handler task;
            # the old 50ms pause let other events interleave and stalled it.
            if shift:
                # Legacy toggle flow: mirror the flip first, otherwise the
                # shift branch of _handle_shift_click_impl (which reads the
                # clicked path's value as the range target) applies the
                # INVERTED polarity to the whole range.
                sel[path] = not sel.get(path, False)
            await _handle_shift_click_impl(SimpleNamespace(args={'shiftKey': shift}),
                                           idx, path, tab, vis)
    else:
        sel[path] = bool(val) if val is not None else not sel.get(path, False)
    # Sync DOM from server state (cheap per-card patch, no full re-render).
    # Fire-and-forget: awaiting run_javascript inside a slotless js_events
    # task can interleave client.connected() waits (see _fast_dupes_js notes).
    if gid in strips:
        checked = bool(sel.get(path, False))
        state.dupes_rendered_sel[path] = checked
        # Fire-and-forget ONLY (never awaited): inside js_events tasks the
        # client may be mid-connected() wait; awaiting the response here is
        # exactly the documented AwaitableResponse misuse. The server dict is
        # already correct — the DOM patch is best-effort.
        card_sel = ('.dupe-strip[data-tab="%s"][data-gid="%s"] .dupe-card[data-path="%s"] .dupe-ckbox'
                    % (tab, gid, path.replace('\\', '\\\\').replace('"', '\\"')))
        _fast_dupes_js('var c=document.querySelector(' + json.dumps(card_sel) + ');'
                       'if (c) c.checked = ' + ('true' if checked else 'false') + ';')


async def handle_dupes_strip_check(gid, path, shift):
    """Back-compat wrapper: checkbox change on a fast dupes strip."""
    await handle_fast_strip_check('dupes', gid, path, shift)

# JS for the fast dupes path: remove DOM cards whose data-path equals one of
# the given paths (passed as ONE JSON-string argument). Written with double
# quotes only, so Python concatenation never nests conflicting quote types.
FAST_DUPES_REMOVE_CARDS_JS = (
    "(function(pathsJson){"
    "JSON.parse(pathsJson).forEach(function(p){"
    "document.querySelectorAll('.dupe-card[data-path=\"' + p.replace(/\"/g, '\\\\\"') + '\"]').forEach"
    "(function(c){c.parentNode && c.parentNode.removeChild(c);});"
    "});})"
)


def _log_gpu_environment():
    """Диагностика GPU при старте: сразу видно, почему программа может работать на CPU."""
    try:
        if torch.cuda.is_available():
            _p = torch.cuda.get_device_properties(0)
            state.add_log(f"✅ GPU: {_p.name}, {_p.total_memory / (1024**3):.0f} ГБ VRAM | CUDA {torch.version.cuda} | torch {torch.__version__}")
        else:
            _cuda_build = getattr(torch.version, 'cuda', None)
            if _cuda_build:
                state.add_log(f"⚠️ CUDA-сборка torch есть ({_cuda_build}), но GPU не обнаружен: проверьте драйвер NVIDIA (nvidia-smi).")
            else:
                state.add_log(f"⚠️ Установлен CPU-вариант PyTorch ({torch.__version__}) — эмбеддинги/NSFW/эстетика будут на CPU!")
                state.add_log("   Исправление: pip uninstall -y torch && pip install torch --index-url https://download.pytorch.org/whl/cu121")
    except Exception:
        pass
    try:
        import onnxruntime as _rt
        _provs = _rt.get_available_providers()
        if 'CUDAExecutionProvider' in _provs:
            state.add_log(f"✅ onnxruntime {_rt.__version__}: GPU-провайдер доступен (тегирование/лица на GPU).")
        elif 'DmlExecutionProvider' in _provs:
            state.add_log(f"✅ onnxruntime {_rt.__version__}: доступен DirectML (тегирование/лица на GPU через DML).")
        else:
            state.add_log(f"⚠️ onnxruntime {_rt.__version__} БЕЗ поддержки GPU ({', '.join(map(str, _provs))}) — тегирование и лица будут МЕДЛЕННЫМИ на CPU!")
            state.add_log("   Исправление: pip uninstall -y onnxruntime onnxruntime-directml && pip install onnxruntime-gpu")
    except ImportError:
        state.add_log("⚠️ onnxruntime не установлен (нужен для тегирования и лиц): pip install onnxruntime-gpu")
    except Exception:
        pass

_log_gpu_environment()

def open_file_native(filepath):
    try: os.startfile(filepath) if os.name == 'nt' else subprocess.call(('xdg-open', filepath))
    except Exception as e: safe_notify(state.page_client, f"Ошибка открытия: {e}", type='negative')

def reveal_file_native(filepath):
    try:
        if os.name == 'nt': # Windows
            subprocess.run(['explorer', '/select,', os.path.normpath(filepath)])
        elif sys.platform == 'darwin': # macOS
            subprocess.run(['open', '-R', filepath])
        else: # Linux
            desktop = os.environ.get('XDG_CURRENT_DESKTOP', '').lower()
            if 'gnome' in desktop or 'unity' in desktop:
                subprocess.Popen(['nautilus', '--select', filepath])
            elif 'kde' in desktop:
                subprocess.Popen(['dolphin', '--select', filepath])
            else: # Fallback для остальных Linux
                subprocess.Popen(['xdg-open', os.path.dirname(filepath)])
    except Exception as e: 
        safe_notify(state.page_client, f"Ошибка открытия папки: {e}", type='negative')

def open_folder_native(folder):
    """Open a folder in the file manager (кнопка «📂» у карточек персонажей)."""
    try:
        if os.name == 'nt':
            os.startfile(folder)
        elif sys.platform == 'darwin':
            subprocess.run(['open', folder])
        else:
            subprocess.Popen(['xdg-open', folder])
    except Exception as e:
        safe_notify(state.page_client, f"Ошибка открытия папки: {e}", type='negative')

def pick_folder_native():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.attributes('-topmost', True)
    root.withdraw()
    folder = filedialog.askdirectory()
    root.destroy()
    return folder

async def select_folder(input_element):
    folder = await run.io_bound(pick_folder_native)
    if folder: input_element.value = folder

async def select_folder_multi(textarea_element):
    folder = await run.io_bound(pick_folder_native)
    if folder:
        current = textarea_element.value.strip()
        textarea_element.value = current + "\n" + folder if current else folder

def clear_folder_cache_multi(paths_str):
    if not paths_str: return
    dirs =[d.strip() for d in paths_str.replace('\r', '\n').split('\n') if d.strip()]
    cleared = 0
    for d in dirs:
        if d in search_engine.files_cache._data:
            del search_engine.files_cache._data[d]
            cleared += 1
    if cleared:
        search_engine.files_cache.save_cache()
        ui.notify(f'Кэш очищен для {cleared} папок!', type='positive')

def pick_file_native():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.attributes('-topmost', True)
    root.withdraw()
    file = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.bmp *.tiff")])
    root.destroy()
    return file

async def select_file(input_element):
    file = await run.io_bound(pick_file_native)
    if file: input_element.value = file

def clear_folder_cache(folder_path):
    if not folder_path: return
    if folder_path in search_engine.files_cache._data:
        del search_engine.files_cache._data[folder_path]
        search_engine.files_cache.save_cache()
        ui.notify(f'Кэш индекса файлов для папки очищен!', type='positive')
    else:
        ui.notify(f'Папка не найдена в индексе (кэш пуст)', type='info')

def update_ui_logs():
    if 'ui_log_element' in globals() and state.logs:
        for msg in state.logs: ui_log_element.push(msg)
        state.logs.clear()

def clear_logs():
    state.full_log_history.clear()
    ui_log_element.clear()
    state.add_log("Логи очищены.")

def copy_logs():
    ui.clipboard.write('\n'.join(state.full_log_history))
    ui.notify('Логи скопированы!', type='positive', color='green')

# --- КРОССПЛАТФОРМЕННОЕ КОПИРОВАНИЕ В БУФЕР ОБМЕНА ---
def copy_image_to_clipboard(path, client=None):
    ext = os.path.splitext(path)[1].lower()
    if ext in SUPPORTED_VIDEOS:
        (client or ui).notify('Видео нельзя скопировать в буфер обмена', type='warning')
        return
    if ext in SUPPORTED_TEXTS:
        (client or ui).notify('Текст нельзя скопировать как картинку', type='warning')
        return
        
    try:
        if os.name == 'nt':
            import ctypes
            from PIL import Image
            import io
            
            # Читаем любую картинку через PIL (отлично понимает webp)
            img = Image.open(path).convert('RGB')
            output = io.BytesIO()
            img.save(output, 'BMP')
            data = output.getvalue()[14:] # Пропускаем 14 байт заголовка BMP-файла
            output.close()
            
            # Используем встроенный ctypes для прямого доступа к API Windows
            CF_DIB = 8
            GMEM_MOVEABLE = 0x0002
            
            # Явно указываем типы, чтобы 64-битные указатели не обрезались до 32-битных
            ctypes.windll.kernel32.GlobalAlloc.restype = ctypes.c_void_p
            ctypes.windll.kernel32.GlobalAlloc.argtypes =[ctypes.c_uint, ctypes.c_size_t]
            ctypes.windll.kernel32.GlobalLock.restype = ctypes.c_void_p
            ctypes.windll.kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
            ctypes.windll.kernel32.GlobalUnlock.restype = ctypes.c_int
            ctypes.windll.kernel32.GlobalUnlock.argtypes =[ctypes.c_void_p]
            ctypes.windll.user32.SetClipboardData.restype = ctypes.c_void_p
            ctypes.windll.user32.SetClipboardData.argtypes =[ctypes.c_uint, ctypes.c_void_p]
            
            hGlobalMem = ctypes.windll.kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
            if not hGlobalMem:
                raise Exception("Не удалось выделить память")
                
            lpGlobalMem = ctypes.windll.kernel32.GlobalLock(hGlobalMem)
            if not lpGlobalMem:
                raise Exception("Не удалось заблокировать память")
                
            ctypes.memmove(lpGlobalMem, data, len(data))
            ctypes.windll.kernel32.GlobalUnlock(hGlobalMem)
            
            if not ctypes.windll.user32.OpenClipboard(0):
                raise Exception("Буфер обмена занят другим процессом")
                
            try:
                ctypes.windll.user32.EmptyClipboard()
                ctypes.windll.user32.SetClipboardData(CF_DIB, hGlobalMem)
            finally:
                ctypes.windll.user32.CloseClipboard()
                
        elif sys.platform == 'darwin':
            abs_path = os.path.abspath(path)
            subprocess.run(['osascript', '-e', f'set the clipboard to (read (POSIX file "{abs_path}") as JPEG picture)'])
        else:
            import mimetypes
            mimetype, _ = mimetypes.guess_type(path)
            if not mimetype: mimetype = 'image/png'
            subprocess.run(['xclip', '-selection', 'clipboard', '-t', mimetype, '-i', path])
            
        (client or ui).notify('Картинка скопирована в буфер обмена!', type='positive')
    except Exception as e:
        (client or ui).notify(f'Ошибка копирования в буфер: {e}', type='negative')

# ==========================================
# Быстрые карточки ленты «Дубликаты» (fast_group_cards)
# ==========================================
# Одна группа рендерится цельным HTML-блоком (ui.html) вместо десятков
# серверных элементов NiceGUI на карточку: 1 сообщение websocket на группу.
# События делегируются в один общий js_events-обработчик страницы.
# Постраничность ВНУТРИ групп убрана: развёрнутая лента показывает все
# карточки группы; при сворачивании остаётся одна строка + чип «ещё N».
FAST_DUPES_COLLAPSED = 24  # Карточен в СВЕРНУТОЙ ленте (одна строка) + чип «ещё N»

FAST_DUPES_CSS = """<style>
.dupe-ctx-root{position:fixed;z-index:9999;display:none;background:#1f2937;border:1px solid #374151;border-radius:6px;box-shadow:0 4px 16px rgba(0,0,0,.55);padding:4px 0;min-width:230px;font-size:14px;color:#e5e7eb}
.dupe-ctx-item{display:block;padding:8px 16px;cursor:pointer;white-space:nowrap}
.dupe-ctx-item:hover{background:rgba(249,115,22,.18)}
.dupe-ctx-sep{height:1px;background:#374151;margin:4px 0}
.dupe-ctx-danger{color:#f87171}
.dupe-strip{display:block;width:100%}
.dupe-strip-cards{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start;width:100%}
/* СВЕРНУТО = одна строка карточек с горизонтальной прокруткой (как в классическом рендере) */
.dupe-strip[data-collapsed="1"] .dupe-strip-cards{flex-wrap:nowrap;overflow-x:auto;padding-bottom:6px}
.dupe-strip[data-collapsed="1"] .dupe-strip-cards::-webkit-scrollbar{height:8px}
.dupe-strip[data-collapsed="1"] .dupe-strip-cards::-webkit-scrollbar-thumb{background:#374151;border-radius:4px}
.dupe-strip[data-collapsed="1"] .dupe-strip-cards::-webkit-scrollbar-track{background:#1f2937;border-radius:4px}
.dupe-card{width:200px;flex-shrink:0;position:relative;background:#111827;border:1px solid #374151;border-radius:.25rem;overflow:hidden;transition:border-color .2s}
.dupe-card:hover{border-color:#f97316}
.dupe-ckbox-wrap{position:absolute;top:8px;left:8px;background:rgba(0,0,0,.6);border-radius:.25rem;padding:0 4px;z-index:10;display:flex;align-items:center}
.dupe-video-badge{position:absolute;top:8px;right:8px;background:rgba(37,99,235,.9);color:#fff;font-size:10px;font-weight:700;padding:2px 6px;border-radius:.25rem;z-index:10;pointer-events:none;box-shadow:0 1px 3px rgba(0,0,0,.4)}
.dupe-thumb{display:block;width:100%;height:150px;object-fit:contain;background:#000;cursor:pointer}
.dupe-meta{padding:8px;display:flex;flex-direction:column;width:100%}
.dupe-meta-row{display:flex;justify-content:space-between;align-items:center}
.dupe-res{color:#4ade80;font-weight:700;font-size:12px}
.dupe-size{color:#facc15;font-weight:700;font-size:12px}
.dupe-name{color:#9ca3af;font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:100%}
.dupe-folder-btn{background:none;border:none;color:#fff;cursor:pointer;padding:0 4px;font-size:14px;line-height:1;display:inline-flex;align-items:center}
.dupe-more-card{width:200px;flex-shrink:0;height:210px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;background:#111827;border:1px dashed #6b7280;border-radius:.25rem;cursor:pointer;transition:border-color .2s}
.dupe-more-card:hover{border-color:#f97316}
.dupe-more-ico{font-size:2.6rem;color:#6b7280;line-height:1}
.dupe-more-label{color:#d1d5db;font-weight:700;font-size:18px;text-align:center}
.dupe-more-hint{color:#fb923c;font-size:10px;text-align:center}
.dupe-ckbox-wrap input.dupe-ckbox{width:18px;height:18px;margin:0;accent-color:#f97316;cursor:pointer;display:block}
/* AI Сортировка (tab=cluster): та же лента, фиолетовый акцент */
.dupe-strip[data-tab="cluster"] .dupe-ckbox-wrap input.dupe-ckbox{accent-color:#a78bfa}
.dupe-strip[data-tab="cluster"] .dupe-card:hover{border-color:#a78bfa}
.dupe-strip[data-tab="cluster"] .dupe-more-card:hover{border-color:#a78bfa}
.dupe-strip[data-tab="cluster"] .dupe-more-hint{color:#c4b5fd}
</style>"""

# Shared context menu markup, built ONCE in the page body (plain DOM, no Vue):
# position:fixed at the cursor, closes on click-away/Escape (handlers in head JS).
FAST_DUPES_CTX_HTML = ('<div id="dupe-ctx-menu" class="dupe-ctx-root">'
                       '<span class="dupe-ctx-item" data-action="copy_path">Скопировать путь</span>'
                       '<span class="dupe-ctx-item" data-action="copy_image">Копировать картинку</span>'
                       '<span class="dupe-ctx-item" data-action="reveal">Открыть папку</span>'
                       '<div class="dupe-ctx-sep"></div>'
                       '<span class="dupe-ctx-item dupe-ctx-danger" data-action="delete">Удалить файл (В корзину)</span>'
                       '</div>')

# Delegated listeners live in a module-level script (registered via
# ui.add_head_html). They are bound ONCE at document level and resolve the
# strip/card/action from the event target at event time (data-attributes), so:
#  - they survive ANY innerHTML re-render of a strip (fast_render() content
#    swaps destroy the old DOM nodes — per-strip listeners would die with them);
#  - no mouseover/late-binding dance and no _dupeBound guards are needed.
FAST_DUPES_JS = """<script>
// NiceGUI client helper: emitEvent(name, ...) emits on the page root and is
// received by ui.on(...) handlers registered on the server side. NOTE: in
// NiceGUI 3.x events emitted via emitEvent reach ONLY page-level (ui.on)
// handlers — element.on('customEvent') on a child element never fires.
window.dupeEvent = function(tab, kind, gid, path, shift, val){
  emitEvent('dupeEvent', {tab: tab, kind: kind, gid: gid, path: path,
                          shift: shift, val: (val === undefined ? null : val)});
};
window.dupeNotify = function(tab, msg){
  emitEvent('dupeNotify', {tab: tab, msg: String(msg)});
};
// Clipboard write via the page client (js_events tasks have no slot stack,
// so ui.clipboard.write -> context.client raises there).
window.dupeCopyPath = function(p){
  if (navigator.clipboard) navigator.clipboard.writeText(String(p));
};
// --- Shared client-side context menu (built once in page body HTML) ---
window.dupeCtxHide = function(){
  var m = document.getElementById('dupe-ctx-menu');
  if (m){ m.style.display = 'none'; m._path = null; }
};
window.dupeCtxShowAt = function(x, y, path){
  var m = document.getElementById('dupe-ctx-menu');
  if (!m) return false;
  m._path = path;
  m.style.display = 'block';
  m.style.left = '0px'; m.style.top = '0px';  // сброс для замера
  var w = m.offsetWidth, h = m.offsetHeight;
  var px = x + w > window.innerWidth ? Math.max(0, window.innerWidth - w - 4) : x;
  var py = y + h > window.innerHeight ? Math.max(0, window.innerHeight - h - 4) : y;
  m.style.left = px + 'px'; m.style.top = py + 'px';
  return true;
};
document.addEventListener('mousedown', function(e){
  var m = document.getElementById('dupe-ctx-menu');
  if (m && m.style.display !== 'none' && !m.contains(e.target)) window.dupeCtxHide();
}, true);
document.addEventListener('keydown', function(e){
  if (e.key === 'Escape') window.dupeCtxHide();
});
// Menu item clicks: action + target path go to the server via ui.on handler.
document.addEventListener('click', function(e){
  var b = e.target && e.target.closest ? e.target.closest('#dupe-ctx-menu .dupe-ctx-item') : null;
  if (!b) return;
  var m = document.getElementById('dupe-ctx-menu');
  var path = (m && m._path) || b.getAttribute('data-path') || '';
  emitEvent('dupeCtxAction', {action: b.getAttribute('data-action'), path: path});
  window.dupeCtxHide();
});
// --- Strip interactions: fully delegated at document level ---
function dupeStripOf(t){
  return t && t.closest ? t.closest('.dupe-strip') : null;
}
document.addEventListener('click', function(e){
  var s = dupeStripOf(e.target);
  if (!s) return;
  var tab = s.getAttribute('data-tab') || 'dupes';
  var gid = parseInt(s.getAttribute('data-gid'), 10);
  var more = e.target.closest('.dupe-more-card');
  if (more){
    emitEvent('dupeExpand', {tab: tab, gid: gid});  // чип «ещё N»: развернуть группу
    return;
  }
  var card = e.target.closest('.dupe-card');
  if (!card) return;
  // Чекбокс обрабатывается на CLICK (MouseEvent несет shiftKey; у change-события
  // модификаторов нет). В Chromium нативный тогл происходит ДО dispatch click,
  // поэтому input.checked здесь — УЖЕ новое состояние карточки.
  if (e.target.classList.contains('dupe-ckbox')){
    window.dupeEvent(tab, 'check', gid, card.getAttribute('data-path'),
                     e.shiftKey ? 1 : 0, e.target.checked ? 1 : 0);
    return;
  }
  var p = card.getAttribute('data-path');
  if (e.target.classList.contains('dupe-thumb'))
    window.dupeEvent(tab, 'open', gid, p, 0);
  else if (e.target.classList.contains('dupe-folder-btn'))
    window.dupeEvent(tab, 'folder', gid, p, 0);
}, false);
document.addEventListener('contextmenu', function(e){
  var card = e.target && e.target.closest ? e.target.closest('.dupe-card') : null;
  if (!card || !dupeStripOf(card)) return;
  e.preventDefault();
  // Client-side menu (position:fixed at the cursor)
  window.dupeCtxShowAt(e.clientX, e.clientY, card.getAttribute('data-path'));
}, false);
</script>"""

# Shared JS->server bridge for all strips on the page: one endpoint,
# never one NiceGUI element per card/group.
def _fast_dupes_js(js):
    """Fire-and-forget run_javascript on the page client captured at render
    time (js_events coroutines have an empty slot stack -> ui.run_javascript
    fails there). Returns the Task so awaiting callers may await it later;
    NEVER await this inline inside a slotless js_events task: the pending
    client.connected() wait would interleave between the caller's steps.

    The response is awaited INSIDE a wrapper coroutine (never by an outer
    await of this helper's return value): NiceGUI 3.10 raises 'AwaitableResponse
    must be awaited immediately after creation or not at all' when the outer
    task awaits it after _spawn scheduled the task past its first step —
    reproducible in ASGI-simulated tests where client.connected() resolves
    while the awaiting task is suspended."""
    client = getattr(state, 'page_client', None) or ui

    async def _run_js():
        try:
            await client.run_javascript(js)
        except Exception:
            pass  # timeout / disconnected client: DOM patch is best-effort
    return _spawn(_run_js())

# ==========================================
# 5. ВЕРСТКА И ИНТЕРФЕЙС NICEGUI
# ==========================================
@ui.page('/')
async def index_page():
    cfg = load_config()
    state.nsfw_threshold = float(cfg.get('nsfw_threshold', 0.45))
    state.flatten_structure = bool(cfg.get('flatten_structure', False))
    state.grid_columns = int(cfg.get('grid_columns', 4))
    state.groups_per_page = int(cfg.get('groups_per_page', 5))
    # Renderer switch for the grouped tabs (default fast; old renderer = fallback)
    state.fast_group_cards = bool(cfg.get('fast_group_cards', True))

    # NiceGUI slot stack is empty inside js_events coroutines: ui.run_javascript /
    # ui.notify there raise RuntimeError("slot stack ... empty"). Capture this
    # page's client at render time and route all fast-path JS/notify through it.
    state.page_client = context.client

    async def _await_refreshable(awaitable):
        # Await an async refreshable's render to completion (ui.refreshable.refresh()
        # returns an AwaitableResponse wrapping the gather of the coroutine).
        if inspect.isawaitable(awaitable):
            await awaitable

    def _refresh_dupes_gallery_sync():
        # Fire-and-forget path (sync callbacks): safe because dupes_gallery_ui is
        # an async refreshable — NiceGUI wraps its re-render in a background task.
        dupes_gallery_ui.refresh()

    def _refresh_dupes_gallery(refresh_cb=None):
        # Async refreshable: must be awaited, otherwise the re-render coroutine
        # runs detached in a background task and its exceptions are swallowed.
        # refresh_cb (optional, test/debug): receives the refreshable instance
        # so a harness can await .refresh() directly instead of introspecting
        # closures (the ui.refreshable descriptor wraps attribute access).
        if refresh_cb is not None:
            refresh_cb(dupes_gallery_ui)
        return dupes_gallery_ui.refresh()

    # ============================================================
    # События быстрых лент (ОБЕ вкладки: Дубликаты и AI Сортировка).
    # emitEvent(...) в браузере эмитит событие на КОРНЕ страницы; в
    # NiceGUI 3.x такие события получают ТОЛЬКО page-level ui.on() handlers —
    # element.on('customEvent') на дочернем элементе НЕ СРАБАТЫВАЕТ никогда
    # (проверено в реальном браузере: probe emitEvent->layout vs child .on).
    # Прежние state.dupes_event_bridge.on(...) регистрации были мертвы:
    # сворачивание, Выделить/Снять/Инверт. и контекстное меню не доходили до
    # сервера. Все события зарегистрированы здесь через ui.on и диспатчатся
    # в замыкания групп через реестры state.dupes_strips / state.cluster_strips.
    # ============================================================
    def _fast_payload(e):
        arg = getattr(e, 'args', None)
        if isinstance(arg, dict):
            return arg
        if isinstance(arg, str):
            try:
                arg = json.loads(arg)
            except Exception:
                return None
        return arg if isinstance(arg, dict) else None

    def _tab_of(payload):
        t = payload.get('tab', 'dupes')
        return t if t in ('dupes', 'cluster') else None

    def _dispatch_gid(payload, tab, fn):
        """Resolve the strip by gid in the tab registry and apply fn(strip)."""
        if not isinstance(payload, dict):
            return None
        try:
            gid = int(payload.get('gid', -1))
        except (TypeError, ValueError):
            return None
        strips, _pg, _sel = _fast_registries(tab)
        strip = strips.get(gid)
        if strip is not None:
            fn(strip)
        return strip

    def _on_strip_event(e):
        # {tab, kind: check/open/folder, gid, path, shift}
        payload = _fast_payload(e)
        _fast_log_evt('dupeEvent', payload)
        if not payload:
            return
        tab = _tab_of(payload)
        if tab is None:
            return
        # События обрабатываются только когда вкладка видима (DOM скрытых
        # панелей недоступен клику, но события могут прийти с задержкой).
        if state.current_tab != ('Dupes' if tab == 'dupes' else 'Cluster'):
            return
        try:
            gid = int(payload.get('gid', -1))
        except (TypeError, ValueError):
            return
        kind = payload.get('kind')
        path = payload.get('path')
        if kind == 'check':
            _spawn(handle_fast_strip_check(tab, gid, path, bool(payload.get('shift')),
                                           payload.get('val')))
        elif kind == 'folder' and path:
            reveal_file_native(path)
        elif kind == 'open' and path:
            _fast_open_dispatch(tab, path)

    ui.on('dupeEvent', _on_strip_event)

    def _on_strip_expand(e):
        # Чип «+ ещё N»: развернуть группу
        payload = _fast_payload(e)
        _fast_log_evt('dupeExpand', payload)
        if not payload:
            return
        tab = _tab_of(payload)
        if tab is None:
            return
        def _expand(strip):
            if not strip['state']['expanded']:
                # через toggle_cb: он и ленту перерисует, и нативную кнопку
                # «Свернуть/Развернуть» в шапке синхронизирует (текст+цвет).
                strip['toggle_cb']()
        _dispatch_gid(payload, tab, _expand)

    ui.on('dupeExpand', _on_strip_expand)

    def _on_strip_notify(e):
        payload = _fast_payload(e)
        if not payload:
            return
        client = getattr(state, 'page_client', None)
        try:
            (client or ui).notify(str(payload.get('msg', '')), type='positive', position='top')
        except Exception:
            pass

    ui.on('dupeNotify', _on_strip_notify)

    # Head CSS/JS are injected once per page load (not per gallery refresh):
    # document-level delegated listeners bind once and survive any re-render.
    if state.fast_group_cards:
        ui.add_head_html(FAST_DUPES_CSS)
        ui.add_head_html(FAST_DUPES_JS)
        state._fast_dupes_css_done = True

    # ONE shared context menu for both grouped tabs (both renderers): a plain
    # client-side div built once in the page, position:fixed at the right-click
    # coordinates. A Quasar QMenu here was pinned to its Vue parent (top-left)
    # and leaked open onto right-clicks of unrelated header inputs; this menu
    # opens ONLY from card right-clicks and closes on click-away/Escape.
    dupe_ctx_html = ui.html(FAST_DUPES_CTX_HTML, sanitize=False)
    # Zero-size inert wrapper (the menu itself stays visible: NiceGUI drops
    # socket events for display:none elements); position:fixed escapes it.
    dupe_ctx_html.classes('w-0 h-0 p-0 m-0 overflow-hidden pointer-events-none')
    def _on_strip_ctx_action(e):
        payload = _fast_payload(e)
        _fast_log_evt('dupeCtxAction', payload)
        if not payload:
            return
        action, path = payload.get('action', ''), payload.get('path', '')
        _fast_log_evt('dupeCtxAction:dispatch', (action, path))
        if not path:
            return
        state.dupe_ctx_path = path
        client = getattr(state, 'page_client', None)  # js_events task: no slot stack
        if action == 'copy_path':
            # Browser clipboard via JS (ui.clipboard.write resolves context.client
            # -> raises in slotless js_events tasks; the page client is captured).
            asyncio.create_task((client or ui).run_javascript(
                'window.dupeCopyPath && window.dupeCopyPath(' + json.dumps(str(path)) + ');'))
        elif action == 'copy_image':
            copy_image_to_clipboard(path, client=client)
        elif action == 'reveal':
            reveal_file_native(path)
        elif action == 'delete':
            _spawn(delete_items([path], payload.get('tab', 'dupes'), client=client))

    ui.on('dupeCtxAction', _on_strip_ctx_action)
    # Fallback for the OLD renderer (NiceGUI anchors): server-side menu
    # kept as a hidden element, positioned at the cursor via run_method('show').
    # Mounted ONLY in fallback mode: a QMenu with target=null logs the Quasar
    # console warning 'Anchor: target "null" not found' on every mount, and the
    # fast renderer never uses it (client-side div menu instead).
    if not state.fast_group_cards:
        with ui.menu().props('target=null fit auto-close').classes('dupe-ctx-menu') as dupe_ctx_menu:
            ui.menu_item('Скопировать путь', on_click=lambda: ui.clipboard.write(getattr(state, 'dupe_ctx_path', '')))
            ui.menu_item('Копировать картинку', on_click=lambda: (p := getattr(state, 'dupe_ctx_path', '')) and copy_image_to_clipboard(p))
            ui.menu_item('Открыть папку', on_click=lambda: (p := getattr(state, 'dupe_ctx_path', '')) and reveal_file_native(p))
            ui.separator()
            ui.menu_item('Удалить файл (В корзину)', on_click=lambda: (p := getattr(state, 'dupe_ctx_path', '')) and delete_items([p], 'dupes')).classes('text-red-400')
        dupe_ctx_menu.set_visibility(False)
    else:
        dupe_ctx_menu = None

    # JS->server hook that needs a page-closure object: the media player
    # (open_media). The fast strips send kind='open' via dupeEvent.
    def _fast_open_dispatch(tab, path):
        strips, _pg, _sel = _fast_registries(tab)
        gid = None
        for gi, s in strips.items():
            if path in s['group']:
                gid = gi
                break
        if gid is None:
            return
        vis = fast_visible_paths(tab, gid)
        open_media(vis.index(path) if path in vis else 0, vis)

    def _open_dupe_ctx_menu(pos):
        # Old-path fallback menu anchor: QMenu honors 'pos' only via show().
        if dupe_ctx_menu is None:
            return  # fast mode: the client-side div menu already handled the click
        try:
            x, y = int(pos.get('clientX', 0)), int(pos.get('clientY', 0))
        except (TypeError, ValueError, AttributeError):
            x = y = 0
        # Fire-and-forget (never awaited inline): run_method's AwaitableResponse
        # must be awaited immediately or not at all, and js_events/simulated
        # contexts cannot await it safely.
        _spawn(dupe_ctx_menu.run_method('show', [{"x": x, "y": y, "top": y, "left": x}]))
    state.dupe_ctx_open = _open_dupe_ctx_menu

    def cancel_all_tasks():
        if state.is_processing:
            search_engine.cancel()         # Флаг для Поиска и Индексатора
            state.is_processing = False    # Флаг для Эстетики и NSFW
            state.add_log("🛑 Отправлен сигнал прерывания...")
            state.status_text = "Останавливаем процессы (завершение текущего батча)..."
            ui.notify('Останавливаем выполнение...', type='warning', position='top')

    ui.colors(primary='#2563eb', secondary='#10b981', accent='#f59e0b', dark='#1e1e2f')
    ui.query('body').classes('bg-[#121212] text-white overflow-hidden m-0 p-0')

    with ui.header().classes('bg-gray-900 border-b border-gray-800 flex justify-between items-center px-4 py-0 shrink-0 h-[60px]'):
        ui.label('🤖 AI Media Organizer Pro').classes('text-xl font-bold tracking-wider text-blue-400 shrink-0')
        
        # Добавляем серый цвет по умолчанию и пропсы для активного состояния
        with ui.tabs().bind_value(state, 'current_tab').classes('h-full text-gray-400 font-semibold').props('active-color=white indicator-color=primary') as tabs:
            tab_search = ui.tab('Search', label='Умный Поиск', icon='search')
            tab_aesthetic = ui.tab('Aesthetic', label='Оценка Эстетики', icon='star')
            tab_nsfw = ui.tab('NSFW', label='NSFW Детектор', icon='visibility_off')
            tab_face = ui.tab('Face', label='Поиск по лицу', icon='face')
            tab_chars = ui.tab('Chars', label='Датасеты', icon='folder_shared')
            tab_tags = ui.tab('Tags', label='Danbooru Теги', icon='label')
            tab_dupes = ui.tab('Dupes', label='Дубликаты', icon='content_copy')
            tab_cluster = ui.tab('Cluster', label='AI Сортировка', icon='auto_awesome_mosaic')
            tab_cache = ui.tab('Cache', label='Индексатор', icon='storage')
            
        ui.button(icon='settings', on_click=lambda: global_settings_dialog.open()).props('flat round dense text-color=white').classes('shrink-0').tooltip('Глобальные настройки')
        
    with ui.dialog() as global_settings_dialog:
        with ui.card().classes('w-[500px] max-w-full bg-gray-900 text-white border border-gray-700'):
            ui.label('Глобальные настройки').classes('text-xl font-bold mb-2 text-blue-400')
            
            ui.number('Порог опасности NSFW (0.0 - 1.0)', value=state.nsfw_threshold, min=0.0, max=1.0, step=0.01, format='%.2f').bind_value(state, 'nsfw_threshold').classes('w-full')
            ui.number('Колонок в сетке (чем больше - тем меньше плитки)', value=state.grid_columns, min=1, max=12, format='%d').bind_value(state, 'grid_columns').classes('w-full mt-2')
            ui.number('Групп на странице (Дубликаты/Сортировка)', value=state.groups_per_page, min=1, max=20, format='%d').bind_value(state, 'groups_per_page').classes('w-full mt-2')
            ui.checkbox('Копировать/Перемещать без структуры папок (в одну директорию)', value=state.flatten_structure).bind_value(state, 'flatten_structure').classes('w-full mt-2')
            
            # --- УПРАВЛЕНИЕ КЭШЕМ ---
            ui.label('Управление базой данных и кэшем').classes('text-lg font-bold mt-6 mb-2 text-red-400')
            
            with ui.row().classes('w-full gap-2 items-center'):
                model_to_clear = ui.select(['Все модели'], value='Все модели', label='Выберите модель для очистки').classes('flex-grow')
                
                def clear_selected_model():
                    if model_to_clear.value == 'Все модели':
                        search_engine.db_cache.clear_model_cache(None)
                        ui.notify("База данных ПОЛНОСТЬЮ очищена и сжата!", type="positive")
                    else:
                        search_engine.db_cache.clear_model_cache(model_to_clear.value)
                        ui.notify(f"Кэш модели {model_to_clear.value} очищен!", type="positive")
                    refresh_models_list()

                ui.button(icon='delete_forever', on_click=clear_selected_model).props('color=red').tooltip('Очистить БД для выбранной модели')

            def refresh_models_list():
                models = search_engine.db_cache.get_all_models()
                model_to_clear.options = ['Все модели'] + models
                model_to_clear.value = 'Все модели'
                model_to_clear.update()

            global_settings_dialog.on('show', refresh_models_list)

            # --- БЛОК ТОЧЕЧНОЙ ОЧИСТКИ ---
            ui.label('Точечная очистка (по категориям)').classes('text-md font-bold mt-6 mb-2 text-orange-400')
            with ui.grid(columns=2).classes('w-full gap-2'):
                def _clear_cache(ctype, name):
                    search_engine.db_cache.clear_specific_cache(ctype)
                    ui.notify(f"Кэш '{name}' успешно очищен!", type='positive')
                
                ui.button('Дубликаты (pHash)', on_click=lambda: _clear_cache('phash', 'Дубликатов')).props('outline color=orange').classes('w-full')
                ui.button('Теги (Danbooru)', on_click=lambda: _clear_cache('tags', 'Тегов')).props('outline color=pink').classes('w-full')
                ui.button('NSFW и Эстетика', on_click=lambda: _clear_cache('nsfw_aes', 'NSFW/Эстетики')).props('outline color=red').classes('w-full')
                ui.button('История поиска', on_click=lambda: _clear_cache('search_history', 'Истории поиска')).props('outline color=blue').classes('w-full').tooltip('Удаляет текстовые запросы (сами ИИ-векторы файлов останутся)')
                ui.button('Лица (InsightFace)', on_click=lambda: _clear_cache('faces', 'Лиц')).props('outline color=teal').classes('w-full')
                ui.button('Сжать базу (VACUUM)', on_click=lambda: _clear_cache('vacuum', 'База сжата')).props('outline color=green').classes('w-full').tooltip('Физически уменьшает файл image_cache.db после удалений')
                ui.label('Освобождает место в БД. После очистки нажмите "Сжать базу", чтобы файл .db уменьшился на диске.').classes('text-[10px] text-gray-500 col-span-2 leading-tight')

            async def cleanup_dead_links():
                ui.notify("Ищем удаленные файлы... Это может занять время", type="info")
                def task():
                    paths = search_engine.db_cache.get_all_paths()
                    dead =[p for p in paths if not os.path.exists(p)]
                    orphan_deleted = {}
                    if dead:
                        search_engine.db_cache.remove_paths(dead)
                        # Каскад: признаки (эмбеддинги/оценки/теги/лица/phash) хешей,
                        # которых больше нет ни на одном пути, тоже удаляются
                        orphan_deleted = search_engine.db_cache.purge_orphan_content_caches()
                        search_engine.db_cache.conn.execute("VACUUM")
                    return len(dead), sum(orphan_deleted.values())
                try:
                    dead_count, orphan_count = await run.io_bound(task)
                    if dead_count > 0:
                        msg = f"Удалено {dead_count} мертвых записей из базы!"
                        if orphan_count: msg += f" Заодно вычищено {orphan_count} осиротевших записей признаков (эмбеддинги/оценки/теги)."
                        ui.notify(msg, type="positive", multi_line=True)
                    else:
                        ui.notify("Мертвых записей не найдено, база в порядке.", type="positive")
                except Exception as e:
                    ui.notify(f"Ошибка: {e}", type="negative")

            def cleanup_thumbnails():
                count = 0
                for f in os.listdir(THUMB_CACHE_DIR):
                    try:
                        os.remove(os.path.join(THUMB_CACHE_DIR, f))
                        count += 1
                    except: pass
                ui.notify(f"Удалено {count} миниатюр", type="positive")

            def cleanup_legacy_thumbnails():
                # Удаляет миниатюры СТАРОГО формата (ключ = md5 пути файла, 32-hex).
                # Новые (префикс c_, ключ = хеш контента) сохраняются: копии и перемещённые
                # файлы получают миниатюры мгновенно, без повторной генерации.
                count = 0
                try: entries = os.listdir(THUMB_CACHE_DIR)
                except OSError: entries = []
                for f in entries:
                    if f.startswith(_THUMB_PREFIX): continue
                    try:
                        os.remove(os.path.join(THUMB_CACHE_DIR, f))
                        count += 1
                    except: pass
                ui.notify(f"Удалено {count} старых миниатюр (по-пути). Миниатюры по хешу контента сохранены.", type="positive")

            def cleanup_file_index():
                search_engine.files_cache._data.clear()
                search_engine.files_cache.save_cache()
                ui.notify("Индекс файлов (кэш путей) сброшен", type="positive")

            async def vacuum_database():
                ui.notify("Начато сжатие базы данных и очистка WAL... Это может занять время.", type="warning")
                def task():
                    db_path = 'image_cache.db'
                    wal_path = db_path + '-wal'
                    
                    # 1. Замеряем исходный размер (DB + WAL)
                    start_db = os.path.getsize(db_path) / (1024*1024) if os.path.exists(db_path) else 0
                    start_wal = os.path.getsize(wal_path) / (1024*1024) if os.path.exists(wal_path) else 0
                    start_total = start_db + start_wal

                    # 2. Выполняем сжатие
                    search_engine.db_cache.conn.execute("VACUUM")
                    
                    # 3. ПРИНУДИТЕЛЬНО очищаем и обрезаем файл WAL до 0 байт!
                    search_engine.db_cache.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                    
                    # 4. Замеряем итоговый размер
                    end_db = os.path.getsize(db_path) / (1024*1024) if os.path.exists(db_path) else 0
                    end_wal = os.path.getsize(wal_path) / (1024*1024) if os.path.exists(wal_path) else 0
                    end_total = end_db + end_wal
                    
                    return start_total, end_total
                    
                try:
                    start_sz, end_sz = await run.io_bound(task)
                    ui.notify(f"База успешно сжата! Было (с WAL): {start_sz:.1f} МБ -> Стало: {end_sz:.1f} МБ", type="positive", timeout=8000)
                except Exception as e:
                    ui.notify(f"Ошибка: {e}", type="negative")
                
            with ui.column().classes('w-full gap-2 mt-4'):
                ui.button('Удалить "Мертвые души" (Файлы, которых больше нет на диске)', on_click=cleanup_dead_links).props('outline color=orange').classes('w-full').tooltip('Чистит пути из БД + каскадно удаляет ИИ-признаки контента, которого больше нет ни на одном пути')
                ui.button('Сжать базу данных (VACUUM)', on_click=vacuum_database).props('outline color=blue').classes('w-full').tooltip('Уменьшает размер файла .db на диске после удаления данных')
                with ui.row().classes('w-full gap-2'):
                    ui.button('Удалить старые миниатюры (по-пути)', on_click=cleanup_legacy_thumbnails).props('outline color=gray').classes('flex-grow').tooltip('Миниатюры старого формата (ключ = путь файла). Новые миниатюры по хешу контента сохранятся: копии и перемещённые файлы получают их мгновенно')
                with ui.row().classes('w-full gap-2'):
                    ui.button('Очистить миниатюры', on_click=cleanup_thumbnails).props('outline color=gray').classes('flex-grow')
                    ui.button('Сбросить индекс папок', on_click=cleanup_file_index).props('outline color=gray').classes('flex-grow')

            async def save_global_settings():
                state.grid_columns = int(state.grid_columns)
                state.groups_per_page = int(state.groups_per_page)
                save_config({
                    'nsfw_threshold': state.nsfw_threshold,
                    'flatten_structure': state.flatten_structure,
                    'grid_columns': state.grid_columns,
                    'groups_per_page': state.groups_per_page,
                })
                ui.notify('Глобальные настройки сохранены', type='positive')
                search_gallery_ui.refresh()
                aesthetic_gallery_ui.refresh()
                nsfw_gallery_ui.refresh()
                face_gallery_ui.refresh()
                tags_gallery_ui.refresh()
                await _await_refreshable(_refresh_dupes_gallery())
                cluster_gallery_ui.refresh()
                global_settings_dialog.close()
                
            ui.button('Сохранить и закрыть', on_click=save_global_settings).classes('w-full mt-6 bg-blue-600 hover:bg-blue-500 font-bold')

    with ui.right_drawer(value=False).props('width=550').classes('bg-gray-900 border-l border-gray-800 p-4 z-50 flex flex-col') as log_drawer:
        with ui.row().classes('w-full flex justify-between items-center mb-2 shrink-0'):
            ui.label('Системные Логи').classes('text-lg font-bold text-white')
            with ui.row().classes('gap-2'):
                ui.button(icon='content_copy', on_click=copy_logs).props('flat round dense text-color=gray').tooltip('Скопировать все логи')
                ui.button(icon='delete_sweep', on_click=clear_logs).props('flat round dense text-color=red').tooltip('Очистить окно логов')
        
        global ui_log_element
        ui_log_element = ui.log().classes('w-full flex-grow bg-black text-green-400 font-mono text-xs p-2 rounded overflow-y-auto whitespace-pre-wrap break-words')

    # --- ДИАЛОГ ДЕБАГА NSFW ---
    with ui.dialog() as nsfw_debug_dialog:
        with ui.card().classes('w-[500px] max-w-full bg-gray-900 text-white border border-gray-700'):
            debug_title = ui.label('Детали NSFW').classes('text-lg font-bold mb-2 break-all')
            debug_container = ui.column().classes('w-full gap-0 max-h-[60vh] overflow-y-auto')
            ui.button('Закрыть', on_click=nsfw_debug_dialog.close).classes('w-full mt-4 bg-gray-800 hover:bg-gray-700')

    def show_nsfw_debug(path, details):
        debug_title.set_text(os.path.basename(path))
        debug_container.clear()
        safe_set = {'safe', 'sfw', 'normal', 'general', 'neutral', 'drawing', 'safe_content', 'anime picture', 'anime'}
        with debug_container:
            # Ограничиваем вывод ТОП-100 категорий, отсекаем < 0.1% вероятности
            sorted_details = sorted(details.items(), key=lambda x: x[1], reverse=True)[:100]
            html_parts = []
            for lbl, prob in sorted_details:
                if prob < 0.001: continue 
                color = "#f87171" if prob > 0.1 and lbl.lower() not in safe_set else "#4ade80" if lbl.lower() in safe_set else "#9ca3af"
                weight = "bold" if prob > 0.1 and lbl.lower() not in safe_set else "normal"
                html_parts.append(f"<div style='display:flex; justify-content:space-between; border-bottom:1px solid #374151; padding:4px 8px; font-family:monospace; font-size:14px;'><span style='color:{color}; font-weight:{weight};'>{lbl}</span><span style='color:{color}; font-weight:{weight};'>{prob*100:.2f}%</span></div>")
            ui.html("".join(html_parts)).classes('w-full')
        nsfw_debug_dialog.open()

    with ui.dialog() as tags_debug_dialog:
        with ui.card().classes('w-[500px] max-w-full bg-gray-900 text-white border border-gray-700'):
            tags_debug_title = ui.label('Теги (Danbooru)').classes('text-lg font-bold mb-2 break-all')
            tags_debug_container = ui.column().classes('w-full gap-0 max-h-[60vh] overflow-y-auto')
            ui.button('Закрыть', on_click=tags_debug_dialog.close).classes('w-full mt-4 bg-gray-800 hover:bg-gray-700')

    def show_tags_debug(path, tags_dict):
        tags_debug_title.set_text(os.path.basename(path))
        tags_debug_container.clear()
        with tags_debug_container:
            # ЖЕСТКОЕ ОГРАНИЧЕНИЕ: Берем только ТОП-150 тегов, чтобы не вешать браузер тысячами строк
            sorted_tags = sorted(tags_dict.items(), key=lambda x: x[1], reverse=True)[:150]
            html_parts = []
            for lbl, prob in sorted_tags:
                if prob < 0.01: continue # Скрываем теги с вероятностью меньше 1%
                html_parts.append(f"<div style='display:flex; justify-content:space-between; border-bottom:1px solid #374151; padding:4px 8px; font-family:monospace; font-size:14px;'><span style='color:#f9a8d4;'>{lbl}</span><span style='color:#9ca3af;'>{prob*100:.2f}%</span></div>")
            
            if len(tags_dict) > 150:
                html_parts.append(f"<div style='text-align:center; padding:8px; color:#6b7280; font-size:12px;'>Показаны топ-150 тегов (скрыто {len(tags_dict)-150} шт. мусора)</div>")
                
            ui.html("".join(html_parts)).classes('w-full')
        tags_debug_dialog.open()

    # --- ПОЛНОЭКРАННЫЙ ПЛЕЕР ---
    def sync_gallery_page():
        if not state.viewer_items: return
        
        # Для кластеров и дубликатов логика плеера работает иначе (внутри группы).
        # Поэтому мы отключаем синхронизацию главной страницы для этих вкладок.
        if state.current_tab in ['Cluster', 'Dupes']:
            return

        target_page = (state.viewer_index // ITEMS_PER_PAGE) + 1
        changed = False
        scroll_id = ""

        # Проверяем, изменилась ли страница, и обновляем интерфейс
        if state.current_tab == 'Search' and state.search_page != target_page:
            state.search_page = target_page
            search_gallery_ui.refresh()
            changed = True
            scroll_id = "search_scroll_area"
        elif state.current_tab == 'Aesthetic' and state.aes_page != target_page:
            state.aes_page = target_page
            aesthetic_gallery_ui.refresh()
            changed = True
            scroll_id = "aes_scroll_area"
        elif state.current_tab == 'NSFW' and state.nsfw_page != target_page:
            state.nsfw_page = target_page
            nsfw_gallery_ui.refresh()
            changed = True
            scroll_id = "nsfw_scroll_area"
        elif state.current_tab == 'Face' and state.face_page != target_page:
            state.face_page = target_page
            face_gallery_ui.refresh()
            changed = True
            scroll_id = "face_scroll_area"
        elif state.current_tab == 'Tags' and state.tags_page != target_page:
            state.tags_page = target_page
            tags_gallery_ui.refresh()
            changed = True
            scroll_id = "tags_scroll_area"

        # Если страница изменилась, прокручиваем список в самое начало
        if changed:
            ui.run_javascript(f'setTimeout(() => {{ let el = document.getElementById("{scroll_id}"); if(el) el.scrollTo({{top: 0, behavior: "instant"}}); }}, 100);')

    # Привязываем функцию sync_gallery_page к событию hide (закрытие диалога)
    with ui.dialog().on('value', lambda e: setattr(state, 'viewer_open', e.value)).on('hide', sync_gallery_page).props('maximized transition-show=fade transition-hide=fade') as media_dialog:
        with ui.element('div') \
            .classes('w-full h-full bg-black/95 p-0 flex flex-col relative items-center justify-center overflow-hidden') \
            .on('wheel.prevent', lambda e: change_media(1 if e.args['deltaY'] > 0 else -1),['deltaY']) \
            .on('click.self', media_dialog.close):
            
            ui.button(icon='close', on_click=media_dialog.close).classes('absolute top-4 right-4 z-50 bg-white/10 hover:bg-white/20 text-white').props('flat round')
            
            ui.button(icon='chevron_left', on_click=lambda: change_media(-1)).classes('absolute left-4 top-1/2 -translate-y-1/2 z-50 bg-white/10 hover:bg-white/20 text-white text-4xl p-2').props('flat round').tooltip('Предыдущий (←)')
            ui.button(icon='chevron_right', on_click=lambda: change_media(1)).classes('absolute right-4 top-1/2 -translate-y-1/2 z-50 bg-white/10 hover:bg-white/20 text-white text-4xl p-2').props('flat round').tooltip('Следующий (→)')
            
            # Отступ p-8 не даст картинке залезть под боковые кнопки
            media_container = ui.element('div') \
                .classes('absolute inset-0 w-full h-full flex items-center justify-center z-0 p-8') \
                .on('click.self', media_dialog.close)
            
            with ui.row().classes('absolute bottom-6 left-1/2 -translate-x-1/2 bg-black/80 border border-gray-700 px-4 py-2 rounded-full text-white flex-nowrap items-center gap-3 z-50 shadow-lg'):
                btn_viewer_select = ui.button(on_click=lambda: toggle_selection()).props('flat round dense size=sm').tooltip('Выделить (Space)')
                lbl_media_name = ui.label().classes('font-mono text-xs text-center whitespace-nowrap overflow-hidden text-ellipsis min-w-[150px] max-w-[400px] px-2')
                ui.button(icon='content_copy', on_click=lambda: copy_image_to_clipboard(state.viewer_items[state.viewer_index])).props('flat round dense size=sm color=white').tooltip('Копировать картинку в буфер (C)')
                ui.button(icon='download', on_click=lambda: download_current_item()).props('flat round dense size=sm color=white').tooltip('Сохранить в Downloads (D)')

    def update_viewer_selection_ui():
        if not state.viewer_items: return
        path = state.viewer_items[state.viewer_index]
        is_selected = False
        if state.current_tab == 'Search' and path in state.sel_search: is_selected = state.sel_search[path]
        elif state.current_tab == 'Aesthetic' and path in state.sel_aes: is_selected = state.sel_aes[path]
        elif state.current_tab == 'NSFW' and path in state.sel_nsfw: is_selected = state.sel_nsfw[path]
        elif state.current_tab == 'Face' and path in state.sel_face: is_selected = state.sel_face[path]
        elif state.current_tab == 'Tags' and path in state.sel_tags: is_selected = state.sel_tags[path]
        elif state.current_tab == 'Cluster' and path in state.sel_cluster: is_selected = state.sel_cluster[path]
        elif state.current_tab == 'Dupes' and path in state.sel_dupes: is_selected = state.sel_dupes[path]
            
        btn_viewer_select._props['icon'] = 'check_box' if is_selected else 'check_box_outline_blank'
        btn_viewer_select._props['color'] = 'green' if is_selected else 'white'
        btn_viewer_select.update()

    def toggle_selection():
        if not state.viewer_items: return
        path = state.viewer_items[state.viewer_index]
        if state.current_tab == 'Search' and path in state.sel_search:
            state.sel_search[path] = not state.sel_search[path]
        elif state.current_tab == 'Aesthetic' and path in state.sel_aes:
            state.sel_aes[path] = not state.sel_aes[path]
        elif state.current_tab == 'NSFW' and path in state.sel_nsfw:
            state.sel_nsfw[path] = not state.sel_nsfw[path]
        elif state.current_tab == 'Face' and path in state.sel_face:
            state.sel_face[path] = not state.sel_face[path]
        elif state.current_tab == 'Tags' and path in state.sel_tags:
            state.sel_tags[path] = not state.sel_tags[path]
        elif state.current_tab == 'Cluster' and path in state.sel_cluster:
            state.sel_cluster[path] = not state.sel_cluster[path]
        elif state.current_tab == 'Dupes' and path in state.sel_dupes:
            state.sel_dupes[path] = not state.sel_dupes[path]
        update_viewer_selection_ui()

    def download_current_item():
        if not state.viewer_items: return
        path = state.viewer_items[state.viewer_index]
        tab = state.current_tab.lower()
        base_dir = getattr(state, f"{tab}_base_dir", state.search_base_dir)
        try:
            dl_dir = os.path.join(str(Path.home()), 'Downloads')
            try:
                rel_path = os.path.relpath(path, base_dir)
                if rel_path.startswith('..') or os.path.isabs(rel_path): rel_path = os.path.basename(path)
            except: rel_path = os.path.basename(path)
                
            dest = os.path.join(dl_dir, rel_path)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            
            if os.path.exists(dest):
                base, ext = os.path.splitext(os.path.basename(dest))
                dest = os.path.join(os.path.dirname(dest), f"{base}_{int(time.time())}{ext}")
                
            shutil.copy2(path, dest)
            ui.notify(f'Сохранено: {rel_path}', type='positive', position='bottom-right', timeout=1500, group='downloads')
        except Exception as e:
            ui.notify(f'Ошибка: {e}', type='negative', position='bottom-right', timeout=2000, group='err_downloads')
        
    def render_viewer():
        media_container.clear()
        if not state.viewer_items: return
        path = state.viewer_items[state.viewer_index]
        safe_path = urllib.parse.quote(path)
        ext = os.path.splitext(path)[1].lower()
        lbl_media_name.set_text(f"{state.viewer_index + 1} / {len(state.viewer_items)} — {os.path.basename(path)}")
        update_viewer_selection_ui()
        
        with media_container:
            if ext in SUPPORTED_VIDEOS:
                ui.video(f'/media/{safe_path}') \
                    .classes('outline-none') \
                    .style('max-width: 100%; max-height: 90vh; width: auto; height: auto; object-fit: contain;') \
                    .props('autoplay controls loop')
            elif ext in SUPPORTED_IMAGES:
                ui.element('img').props(f'src="/media/{safe_path}"') \
                    .classes('outline-none cursor-pointer') \
                    .style('max-width: 100%; max-height: 90vh; width: auto; height: auto; object-fit: contain;') \
                    .on('click', media_dialog.close)
            else:
                ui.icon('article', size='15rem').classes('text-gray-500 cursor-pointer').on('click', media_dialog.close)

    def open_media(index, items):
        state.viewer_index = index
        state.viewer_items = items
        state.viewer_open = True
        render_viewer()
        media_dialog.open()

    def change_media(delta):
        new_idx = state.viewer_index + delta
        if 0 <= new_idx < len(state.viewer_items):
            state.viewer_index = new_idx
            render_viewer()

    def handle_keyboard(e):
        if not e.action.keydown or not state.viewer_open: return
        if e.key.arrow_right: change_media(1)
        elif e.key.arrow_left: change_media(-1)
        elif e.key.space: toggle_selection()
        elif e.key.name and e.key.name.lower() == 'd': download_current_item()
        elif e.key.name and e.key.name.lower() == 'c': copy_image_to_clipboard(state.viewer_items[state.viewer_index])
        elif e.key.name == 'Delete': 
            path = state.viewer_items[state.viewer_index]
            tab = state.current_tab.lower()
            if tab == 'search': tab_name = 'search'
            elif tab == 'aesthetic': tab_name = 'aes'
            elif tab == 'nsfw': tab_name = 'nsfw'
            elif tab == 'face': tab_name = 'face'
            elif tab == 'tags': tab_name = 'tags'
            elif tab == 'dupes': tab_name = 'dupes'
            elif tab == 'cluster': tab_name = 'cluster'
            
            # Закрываем плеер, если удалили последний файл
            if len(state.viewer_items) <= 1:
                media_dialog.close()
            else:
                change_media(1 if state.viewer_index < len(state.viewer_items)-1 else -1)
            
            delete_items([path], tab_name)

    ui.keyboard(on_key=handle_keyboard, ignore=['input', 'textarea', 'select'])

    # --- ЭКСПОРТ HTML ---
    async def export_html_action(tab='search'):
        folder = await run.io_bound(pick_folder_native)
        if not folder: return
        
        html_path = os.path.join(folder, f"gallery_{tab}.html")
        ui.notify("Создание HTML галереи...", type='info')
        
        items = getattr(state, f"{tab}_results",[])
        filter_val = getattr(state, f"{tab}_res_filter", 'Все')
        
        def _export():
            html_content =[
                "<html><body style='background-color:#1e1e1e; color:white; font-family:sans-serif;'>",
                f"<h2>Экспорт результатов</h2>",
                "<div style='display:flex; flex-wrap:wrap; gap:15px;'>"
            ]
            
            for item in items:
                path = item[1]
                
                if filter_val == 'Картинки' and not path.lower().endswith(SUPPORTED_IMAGES): continue
                if filter_val == 'Видео' and not path.lower().endswith(SUPPORTED_VIDEOS): continue
                
                if tab == 'search': label_text = f"Score: {item[0]:.3f}"
                elif tab == 'aes': label_text = f"★ {item[0]:.2f} (Пик: {item[2]:.2f})"
                elif tab == 'nsfw': label_text = f"🚨 Danger: {item[0]*100:.1f}% | {item[2].upper()}"
                elif tab == 'face': label_text = f"Match: {item[0]*100:.1f}%"
                elif tab == 'tags': label_text = f"Tags Score: {item[0]:.2f}"
                    
                uri = Path(path).absolute().as_uri()
                ext = os.path.splitext(path)[1].lower()
                
                if ext in SUPPORTED_VIDEOS:
                    path_hash = hashlib.md5(path.encode('utf-8')).hexdigest()
                    thumb_path = os.path.join(THUMB_CACHE_DIR, f"{path_hash}.jpg")
                    if not os.path.exists(thumb_path):
                        try:
                            with av.open(path) as container:
                                for frame in container.decode(video=0):
                                    img = frame.to_image()
                                    img.thumbnail((300, 300))
                                    img.convert('RGB').save(thumb_path, format="JPEG", quality=80)
                                    break
                        except: pass
                    
                    thumb_uri = Path(thumb_path).absolute().as_uri() if os.path.exists(thumb_path) else uri
                    
                    html_content.append(
                        f"<div style='background:#2d2d2d; padding:10px; border-radius:8px; text-align:center; max-width:320px;'>"
                        f"<a href='{uri}' target='_blank' title='Кликните, чтобы открыть видео'>"
                        f"<div style='position:relative; width:300px; height:200px; background:#111; border-radius:4px; display:flex; align-items:center; justify-content:center; overflow:hidden;'>"
                        f"<img src='{thumb_uri}' style='max-width:100%; max-height:100%; object-fit:contain;'>"
                        f"<div style='position:absolute; top:5px; right:5px; background:rgba(0,0,0,0.7); padding:3px 6px; border-radius:4px; font-size:12px;'>▶ Video</div>"
                        f"</div></a>"
                        f"<h4 style='margin:10px 0 5px 0; color:#4caf50;'>{label_text}</h4>"
                        f"<div style='font-size:11px; color:#aaa; word-wrap:break-word;'>{os.path.basename(path)}</div></div>"
                    )
                else:
                    html_content.append(
                        f"<div style='background:#2d2d2d; padding:10px; border-radius:8px; text-align:center; max-width:320px;'>"
                        f"<a href='{uri}' target='_blank'>"
                        f"<div style='width:300px; height:200px; background:#111; border-radius:4px; display:flex; align-items:center; justify-content:center; overflow:hidden;'>"
                        f"<img src='{uri}' style='max-width:100%; max-height:100%; object-fit:contain;'></div></a>"
                        f"<h4 style='margin:10px 0 5px 0; color:#4caf50;'>{label_text}</h4>"
                        f"<div style='font-size:11px; color:#aaa; word-wrap:break-word;'>{os.path.basename(path)}</div></div>"
                    )
            html_content.append("</div></body></html>")
            
            try:
                with open(html_path, "w", encoding="utf-8") as f: f.write("\n".join(html_content))
                return True
            except Exception as e:
                return e

        res = await run.io_bound(_export)
        if res is True:
            ui.notify(f"Галерея сохранена: {html_path}", type='positive')
        else:
            ui.notify(f"Ошибка экспорта: {res}", type='negative')

    # --- БЕЗОПАСНОЕ ОБНОВЛЕНИЕ UI ---
    def refresh_tab_ui(tab_name):
        if tab_name == 'search': search_gallery_ui.refresh()
        elif tab_name == 'aes': aesthetic_gallery_ui.refresh()
        elif tab_name == 'nsfw': nsfw_gallery_ui.refresh()
        elif tab_name == 'face': face_gallery_ui.refresh()
        elif tab_name == 'chars': characters_gallery_ui.refresh()
        elif tab_name == 'tags': tags_gallery_ui.refresh()
        elif tab_name == 'dupes': dupes_gallery_ui.refresh()
        elif tab_name == 'cluster': cluster_gallery_ui.refresh()

    def get_physical_info(p):
        try:
            size_mb = os.path.getsize(p) / (1024 * 1024)
            w, h_dim = 0, 0
            ext = os.path.splitext(p)[1].lower()
            if ext in SUPPORTED_IMAGES:
                with Image.open(p) as img:
                    w, h_dim = img.size
            elif ext in SUPPORTED_VIDEOS:
                with av.open(p) as container:
                    stream = container.streams.video[0]
                    w, h_dim = stream.width, stream.height
            return size_mb, w, h_dim
        except Exception:
            return 0.0, 0, 0

    # Memoized physical-filter results (dupes tab performance).
    # Key: filter params + sorted path list. The cached set is only returned
    # when the current path multiset matches exactly, so replacing
    # state.dupes_results naturally invalidates by key; explicit bumps below
    # cover filter-param changes and deletions in this tab.
    _phys_filter_memo = {'ver': 0}
    _PHYS_MEMO_CAP = 8

    def _bump_phys_memo():
        _phys_filter_memo['ver'] += 1

    async def get_physically_valid_paths_async(paths):
        if not paths: return set()
        min_r = state.filter_min_res
        max_r = state.filter_max_res
        min_s = state.filter_min_size
        max_s = state.filter_max_size
        orient = state.filter_orientation

        if min_r <= 0 and max_r >= 10000 and min_s <= 0.0 and max_s >= 10000 and orient == 'Любая':
            return set(paths)

        memo = getattr(state, '_phys_filter_memo', None)
        if memo is None:
            memo = {}
            state._phys_filter_memo = memo
        memo_key = (min_r, max_r, min_s, max_s, orient, _phys_filter_memo['ver'], tuple(sorted(paths)))
        if memo_key in memo:
            return memo[memo_key]

        def _filter_task():
            c = search_engine.db_cache.conn.cursor()
            file_infos = {}
            chunk_size = 900
            for i in range(0, len(paths), chunk_size):
                chunk = paths[i:i+chunk_size]
                ph = ','.join(['?']*len(chunk))
                c.execute(f"SELECT path, size_mb, width, height FROM files WHERE path IN ({ph})", chunk)
                for row in c.fetchall():
                    file_infos[row[0]] = (row[1], row[2], row[3])
            
            valid = set()
            db_needs_commit = False
            
            for p in paths:
                info = file_infos.get(p)
                if not info or info[1] is None or info[2] is None:
                    size_mb, w, h = get_physical_info(p)
                    hash_val = search_engine.db_cache.get_hash_by_path(p) or get_fast_hash(p)
                    try: _mt = os.path.getmtime(p)
                    except OSError: _mt = None
                    c.execute("INSERT OR REPLACE INTO files (hash, path, size_mb, width, height, mtime) VALUES (?, ?, ?, ?, ?, ?)", (hash_val, p, size_mb, w, h, _mt))
                    db_needs_commit = True
                else:
                    size_mb, w, h = info
                    
                if size_mb is not None and (size_mb < min_s or size_mb > max_s): continue
                
                max_dim = max(w, h) if w and h else 0
                if max_dim > 0:
                    if max_dim < min_r or max_dim > max_r: continue
                    if orient != 'Любая':
                        if orient == 'Горизонтальная' and w <= h * 1.05: continue
                        if orient == 'Вертикальная' and h <= w * 1.05: continue
                        if orient == 'Квадрат' and (w > h * 1.05 or h > w * 1.05): continue
                
                valid.add(p)
                
            if db_needs_commit:
                search_engine.db_cache.conn.commit()
            return valid

        result = await run.io_bound(_filter_task)
        if len(memo) >= _PHYS_MEMO_CAP:
            memo.clear()
        memo[memo_key] = result
        return result

    async def apply_physical_filters_async(results_list):
        if not results_list: return[]
        
        min_r = state.filter_min_res
        max_r = state.filter_max_res
        min_s = state.filter_min_size
        max_s = state.filter_max_size
        orient = state.filter_orientation

        # Если фильтры по умолчанию, мы можем сразу вернуть исходный список без обращений к БД или диску!
        if min_r <= 0 and max_r >= 10000 and min_s <= 0.0 and max_s >= 10000 and orient == 'Любая':
            return results_list

        def _filter_task():
            c = search_engine.db_cache.conn.cursor()
            paths = [item[1] for item in results_list]
            file_infos = {}
            
            # Запрашиваем из базы только те пути, которые реально попали в поиск
            chunk_size = 900
            for i in range(0, len(paths), chunk_size):
                chunk = paths[i:i+chunk_size]
                ph = ','.join(['?']*len(chunk))
                c.execute(f"SELECT path, size_mb, width, height FROM files WHERE path IN ({ph})", chunk)
                for row in c.fetchall():
                    file_infos[row[0]] = (row[1], row[2], row[3])
            
            filtered =[]
            db_needs_commit = False
            
            for item in results_list:
                p = item[1]
                info = file_infos.get(p)
                
                # Если в базе нет размеров (старый кэш или файл не индексировался), то открываем файл
                if not info or info[1] is None or info[2] is None:
                    size_mb, w, h = get_physical_info(p)
                    hash_val = search_engine.db_cache.get_hash_by_path(p) or get_fast_hash(p)
                    try: _mt = os.path.getmtime(p)
                    except OSError: _mt = None
                    c.execute("INSERT OR REPLACE INTO files (hash, path, size_mb, width, height, mtime) VALUES (?, ?, ?, ?, ?, ?)", (hash_val, p, size_mb, w, h, _mt))
                    db_needs_commit = True
                else:
                    size_mb, w, h = info
                    
                if size_mb is not None and (size_mb < min_s or size_mb > max_s): continue
                
                max_dim = max(w, h) if w and h else 0
                if max_dim > 0:
                    if max_dim < min_r or max_dim > max_r: continue
                    if orient != 'Любая':
                        if orient == 'Горизонтальная' and w <= h * 1.05: continue
                        if orient == 'Вертикальная' and h <= w * 1.05: continue
                        if orient == 'Квадрат' and (w > h * 1.05 or h > w * 1.05): continue
                
                filtered.append(item)
                
            if db_needs_commit:
                search_engine.db_cache.conn.commit()
            return filtered

        return await run.io_bound(_filter_task)

    async def delete_items(paths, tab_name, client=None):
        # client: page client captured at render time; required when called from
        # js_events tasks (empty slot stack -> ui.notify/run_javascript fail).
        cli = client or getattr(state, 'page_client', None) or ui
        if not paths: return
        attr_name = "aesthetic_results" if tab_name == "aes" else f"{tab_name}_results"
        
        # Выносим физическое удаление файлов и работу с БД в отдельный поток
        def _trash_files():
            import ctypes
            # Инициализация COM-библиотеки для фонового потока на Windows
            if os.name == 'nt':
                ctypes.windll.ole32.CoInitialize(None)
            try:
                deleted_count = 0
                for p in paths:
                    try:
                        send2trash(os.path.normpath(p))
                        deleted_count += 1
                        search_engine.db_cache.remove_paths([p])
                    except Exception as e:
                        state.add_log(f"Ошибка удаления {p}: {e}")
                return deleted_count
            finally:
                # Освобождение COM-ресурсов
                if os.name == 'nt':
                    ctypes.windll.ole32.CoUninitialize()

        safe_notify(cli, "Удаление файлов...", type='info')
        deleted = await run.io_bound(_trash_files)
        
        # File deletion changes existence on disk: invalidate the physical-filter memo
        if getattr(state, '_phys_filter_memo', None) is not None:
            _bump_phys_memo()

        # Обновление списков в состоянии делаем в основном потоке
        res_list = getattr(state, attr_name)
        if tab_name == 'dupes':
            new_dupes =[]
            for g in res_list:
                new_g =[item for item in g["paths"] if item not in paths]
                if len(new_g) > 1: new_dupes.append({"name": g["name"], "paths": new_g})
            setattr(state, attr_name, new_dupes)
        elif tab_name == 'cluster':
            new_clusters =[]
            for c in res_list:
                new_paths = [item for item in c["paths"] if item not in paths]
                if len(new_paths) > 0: new_clusters.append({"name": c["name"], "paths": new_paths})
            setattr(state, attr_name, new_clusters)
        else:
            setattr(state, attr_name, [item for item in res_list if item[1] not in paths])
            
        safe_notify(cli, f"🗑️ Отправлено в корзину: {deleted} шт.", type='positive', color='red')
        sel_dict = getattr(state, f"sel_{tab_name}")
        for p in paths:
            if p in sel_dict: del sel_dict[p]
        # Быстрый рендер: DOM живёт между полными ре-рендерами — убираем удалённые карточки сразу
        if tab_name in ('dupes', 'cluster') and state.fast_group_cards and getattr(state, 'dupes_strips' if tab_name == 'dupes' else 'cluster_strips', None):
            # One JS call for ALL deleted paths (single task). The JS string is
            # a module constant (FAST_DUPES_REMOVE_CARDS_JS): it takes the path
            # list as one JSON-string argument — no per-path quoting here.
            # Never awaited inline: js_events tasks are slotless and the client
            # may be mid-connected(); AwaitableResponse сам отправляет JS в
            # fire-and-forget режиме при создании —await тут только вредил бы
            # (гонка с внутренним _fire(): RuntimeError 'must be awaited
            # immediately after creation or not at all').
            cli.run_javascript(
                FAST_DUPES_REMOVE_CARDS_JS + '(' + json.dumps(json.dumps(
                    [str(p) for p in paths])) + '));')
        refresh_tab_ui(tab_name)

    # --- ПАКЕТНЫЕ ДЕЙСТВИЯ (ОПТИМИЗИРОВАНО ДЛЯ O(1) ДОСТУПА) ---
    async def execute_batch(action='copy', tab='search', prepend_score=False, export_txt=False, txt_threshold=0.1):
        sel_dict = getattr(state, f"sel_{tab}")
        selected_paths =[p for p, checked in sel_dict.items() if checked]
        if not selected_paths:
            return ui.notify('Ничего не выбрано!', type='warning')
            
        if action == 'export_txt_inplace':
            folder = "inplace"
        else:
            folder = await run.io_bound(pick_folder_native)
            if not folder: return
        
        base_dir = getattr(state, f"{tab}_base_dir", state.search_base_dir)
        ui.notify(f"Начато {action} для {len(selected_paths)} файлов...", type='info')

        def _process_files():
            success = 0
            moved_paths = set()
            
            # Предварительное кэширование словарей для O(1) поиска (исключает зависания при тысячах файлов)
            score_dict = {}
            if tab == 'search': score_dict = {p: s for s, p in state.search_results}
            elif tab == 'aes': score_dict = {p: (s, m) for s, p, m in state.aesthetic_results}
            elif tab == 'nsfw': score_dict = {p: (d, l, dt) for d, p, l, dt in state.nsfw_results}
            elif tab == 'face': score_dict = {p: s for s, p in state.face_results}
            elif tab == 'tags': score_dict = {p: t for s, p, t in state.tags_results}

            for path in selected_paths:
                if action == 'export_txt_inplace':
                    dest = path
                else:
                    try:
                        rel_path = os.path.relpath(path, base_dir)
                        if rel_path.startswith('..') or os.path.isabs(rel_path): rel_path = os.path.basename(path)
                    except Exception: rel_path = os.path.basename(path)
                        
                    rel_dir, fname = os.path.split(rel_path)
                    if state.flatten_structure:
                        rel_dir = ""

                    prefix = ""
                    if prepend_score:
                        if tab == 'search': prefix = f"{score_dict.get(path, 0):.3f}_"
                        elif tab == 'aes': prefix = f"{score_dict.get(path, (0, 0))[0]:05.2f}_"
                        elif tab == 'nsfw': prefix = f"{score_dict.get(path, (0, '', {}))[0]*100:05.1f}_"
                        elif tab == 'face': prefix = f"{score_dict.get(path, 0)*100:05.1f}_"
                            
                    dest = os.path.join(folder, rel_dir, prefix + fname)
                    if action in ('copy', 'move', 'export_txt'):
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                
                try:
                    if action == 'copy': shutil.copy2(path, dest)
                    elif action == 'move': 
                        shutil.move(path, dest)
                        moved_paths.add(path)
                    
                    if export_txt and tab == 'tags':
                        txt_dest = os.path.splitext(dest)[0] + '.txt'
                        tags_dict = score_dict.get(path)
                        if tags_dict is not None:
                            sorted_tags = sorted(tags_dict.items(), key=lambda x: x[1], reverse=True)
                            valid_tags =[t.replace('_', ' ') for t, s in sorted_tags if s >= txt_threshold]
                            with open(txt_dest, 'w', encoding='utf-8') as f:
                                f.write(", ".join(valid_tags))
                    success += 1
                except Exception as e: state.add_log(f"Ошибка {path}: {e}")
            return success, moved_paths

        success, moved_paths = await run.io_bound(_process_files)
                
        ui.notify(f'Успешно: {success} файлов', type='positive')
        
        if action == 'move' and moved_paths:
            setattr(state, f"{tab}_results",[i for i in getattr(state, f"{tab}_results") if i[1] not in moved_paths])
            refresh_tab_ui(tab)

    async def handle_shift_click(e, idx, path, tab, custom_paths=None):
        await _handle_shift_click_impl(e, idx, path, tab, custom_paths)

    async def set_all(tab, value):
        # Даем UI перерисоваться перед лагом
        await asyncio.sleep(0.01) 
        
        if tab == 'dupes':
            for g in state.dupes_results:
                for p in g["paths"]: state.sel_dupes[p] = value
            if not dupes_soft_render(range(len(state.dupes_page_groups))):
                await _await_refreshable(_refresh_dupes_gallery())
            return 
        if tab == 'cluster':
            for c in state.cluster_results:
                for p in c["paths"]: state.sel_cluster[p] = value
            # Быстрый путь: ре-рендер только лент, чьё выделение изменилось
            if not fast_soft_render('cluster', range(len(state.cluster_page_groups))):
                cluster_gallery_ui.refresh()
            return
            
        filter_val = getattr(state, f"{tab}_res_filter")
        sel_dict = getattr(state, f"sel_{tab}")
        
        # Если элементов слишком много, можно использовать io_bound, но обычно dict comprehension работает мгновенно. 
        # Главное - освободить поток перед рефрешем
        for item in getattr(state, f"{tab}_results"):
            p = item[1]
            if filter_val == 'Картинки' and not p.lower().endswith(SUPPORTED_IMAGES): continue
            if filter_val == 'Видео' and not p.lower().endswith(SUPPORTED_VIDEOS): continue
            if p in sel_dict: sel_dict[p] = value
            
        # Обновляем UI
        if tab == 'search': search_gallery_ui.refresh()
        elif tab == 'aes': aesthetic_gallery_ui.refresh()
        elif tab == 'nsfw': nsfw_gallery_ui.refresh()
        elif tab == 'face': face_gallery_ui.refresh()
        elif tab == 'tags': tags_gallery_ui.refresh()

    # --- КОМПОНЕНТЫ ГАЛЕРЕИ ---
    @ui.refreshable
    async def search_gallery_ui():
        if not state.search_results:
            ui.label("Здесь появятся результаты...").classes("text-gray-400 m-4")
            return

        await asyncio.sleep(0.001)

        filtered_results =[]
        for item in state.search_results:
            p = item[1].lower()
            if state.search_res_filter == 'Картинки' and not p.endswith(SUPPORTED_IMAGES): continue
            if state.search_res_filter == 'Видео' and not p.endswith(SUPPORTED_VIDEOS): continue
            filtered_results.append(item)
            
        filtered_results = await apply_physical_filters_async(filtered_results)

        total_pages = max(1, (len(filtered_results) + ITEMS_PER_PAGE - 1) // ITEMS_PER_PAGE)
        if state.search_page > total_pages: state.search_page = 1

        def change_page(d):
            state.search_page = max(1, min(total_pages, state.search_page + d))
            search_gallery_ui.refresh()

        def apply_filter(e):
            state.search_res_filter = e.value
            state.search_page = 1
            search_gallery_ui.refresh()

        with ui.column().classes('w-full h-full flex flex-col p-0 m-0 gap-0 relative'):
            with ui.column().classes('w-full shrink-0 bg-gray-900 p-4 pb-2 border-b border-gray-800 z-20 gap-0 shadow-md'):
                with ui.row().classes('w-full flex justify-between items-center p-2 bg-gray-800 rounded-lg mb-2'):
                    with ui.row().classes('gap-2 items-center'):
                        ui.button('Выбрать всё', on_click=lambda: ui.timer(0, lambda: set_all('search', True), once=True)).props('outline color=white dense')
                        ui.button('Снять всё', on_click=lambda: ui.timer(0, lambda: set_all('search', False), once=True)).props('outline color=white dense')
                        ui.toggle(['Все', 'Картинки', 'Видео'], value=state.search_res_filter, on_change=apply_filter).classes('text-xs ml-2')
                        ui.button(icon='filter_alt', on_click=lambda: (setattr(state, 'show_phys_filters', not getattr(state, 'show_phys_filters', False)), search_gallery_ui.refresh())).props('flat color=gray dense').tooltip('Доп. фильтры')
                    with ui.row().classes('gap-2 items-center'):
                        ui.button('HTML Экспорт', icon='html', on_click=lambda: _spawn(export_html_action('search'))).props('color=purple dense outline')
                        ui.button('Копировать ✔', icon='content_copy', on_click=lambda: _spawn(execute_batch('copy', 'search', chk_prefix_search.value))).props('color=blue dense')
                        ui.button('Переместить ✔', icon='drive_file_move', on_click=lambda: _spawn(execute_batch('move', 'search', chk_prefix_search.value))).props('color=red dense')
                        ui.button('УДАЛИТЬ ✔', icon='delete_forever', on_click=lambda: _spawn(delete_items([p for p, c in state.sel_search.items() if c], 'search'))).props('color=red-10 text-white dense')
                
                if getattr(state, 'show_phys_filters', False):
                    with ui.row().classes('w-full bg-gray-800/50 p-2 rounded-lg mb-2 items-end gap-4 border border-gray-700'):
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Разрешение (Max сторона, px):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.0f').bind_value(state, 'filter_min_res').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.0f').bind_value(state, 'filter_max_res').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Вес (МБ):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.1f').bind_value(state, 'filter_min_size').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.1f').bind_value(state, 'filter_max_size').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Ориентация:').classes('text-xs text-gray-400')
                            ui.select(['Любая', 'Горизонтальная', 'Вертикальная', 'Квадрат'], value='Любая').bind_value(state, 'filter_orientation').classes('w-full')
                        ui.button('Применить', on_click=search_gallery_ui.refresh).props('outline color=blue').classes('h-[40px]')

                with ui.row().classes('w-full justify-center my-0 items-center gap-4'):
                    ui.button(icon='chevron_left', on_click=lambda: change_page(-1)).props('flat outline color=white')
                    ui.label(f'Страница {state.search_page} из {total_pages}').classes('text-gray-300 font-bold')
                    ui.button(icon='chevron_right', on_click=lambda: change_page(1)).props('flat outline color=white')

            scroll_id = 'search_scroll_area'
            with ui.column().classes('w-full flex-1 overflow-y-auto p-4 relative').props(f'id="{scroll_id}"'):
                start_idx = (state.search_page - 1) * ITEMS_PER_PAGE
                page_items = filtered_results[start_idx : start_idx + ITEMS_PER_PAGE]
                all_paths =[p for s, p in filtered_results]
                _path_idx = {p: i for i, p in enumerate(all_paths)}

                if not page_items:
                    ui.label("Нет файлов, подходящих под выбранный фильтр.").classes("text-gray-400 m-4")

                with ui.grid(columns=int(state.grid_columns)).classes('w-full gap-6 pb-10'):
                    for score, path in page_items:
                        safe_path = urllib.parse.quote(path)
                        global_index = _path_idx[path]
                        
                        with ui.card().classes('bg-gray-800 border border-gray-700 hover:border-blue-500 transition-colors p-0 overflow-hidden relative'):
                            with ui.row().classes('absolute top-2 left-2 bg-black/60 rounded px-1 z-10'):
                                ui.checkbox().bind_value(state.sel_search, path).on('click', lambda e, i=global_index, p=path: _dupes_shift_click(e, i, p, 'search'), ['shiftKey'])
                            
                            if path.lower().endswith(SUPPORTED_VIDEOS):
                                ui.label('▶ ВИДЕО').classes('absolute top-2 right-2 bg-blue-600/90 text-white text-[10px] font-bold px-1.5 py-0.5 rounded z-10 pointer-events-none shadow')

                            with ui.context_menu():
                                ui.menu_item('Скопировать путь', on_click=lambda p=path: ui.clipboard.write(p))
                                ui.menu_item('Копировать картинку', on_click=lambda p=path: copy_image_to_clipboard(p))
                                ui.menu_item('Открыть папку', on_click=lambda p=path: reveal_file_native(p))
                                ui.separator()
                                ui.menu_item('Удалить файл (В корзину)', on_click=lambda p=path: _spawn(delete_items([p], 'search'))).classes('text-red-400')

                            if os.path.splitext(path)[1].lower() in SUPPORTED_TEXTS:
                                ui.icon('article', size='4rem').classes('w-full aspect-square flex items-center justify-center bg-gray-900 cursor-pointer text-gray-500').on('click', lambda p=path: open_file_native(p))
                            else:
                                ui.image(f"/thumb/{safe_path}").classes('w-full aspect-square object-contain cursor-pointer bg-black').props('fit=contain loading="lazy"').on('click', lambda e, idx=global_index: open_media(idx, all_paths))
                            
                            with ui.row().classes('w-full justify-between items-center p-2 bg-gray-800'):
                                ui.label(f"Score: {score:.3f}").classes('text-green-400 font-bold text-sm')
                                ui.button(icon='folder', on_click=lambda p=path: reveal_file_native(p)).props('flat round dense color=white')
                            ui.label(os.path.basename(path)).classes('text-xs text-gray-400 px-2 pb-2 truncate w-full').tooltip(path)

            ui.button(icon='keyboard_arrow_up', on_click=lambda: _fire_js(f'document.getElementById("{scroll_id}").scrollTo({{top: 0, behavior: "smooth"}})')).props('round color=blue').classes('absolute bottom-6 right-6 z-50 shadow-lg').tooltip('Наверх')

    @ui.refreshable
    async def aesthetic_gallery_ui():
        if not state.aesthetic_results:
            ui.label("Здесь появятся топовые фото/видео...").classes("text-gray-400 m-4")
            return

        await asyncio.sleep(0.001)

        filtered_results =[]
        for item in state.aesthetic_results:
            p = item[1].lower()
            if state.aes_res_filter == 'Картинки' and not p.endswith(SUPPORTED_IMAGES): continue
            if state.aes_res_filter == 'Видео' and not p.endswith(SUPPORTED_VIDEOS): continue
            filtered_results.append(item)
            
        filtered_results = await apply_physical_filters_async(filtered_results)

        total_pages = max(1, (len(filtered_results) + ITEMS_PER_PAGE - 1) // ITEMS_PER_PAGE)
        if state.aes_page > total_pages: state.aes_page = 1

        def change_page(d):
            state.aes_page = max(1, min(total_pages, state.aes_page + d))
            aesthetic_gallery_ui.refresh()

        def apply_filter(e):
            state.aes_res_filter = e.value
            state.aes_page = 1
            aesthetic_gallery_ui.refresh()

        with ui.column().classes('w-full h-full flex flex-col p-0 m-0 gap-0 relative'):
            with ui.column().classes('w-full shrink-0 bg-gray-900 p-4 pb-2 border-b border-gray-800 z-20 gap-0 shadow-md'):
                with ui.row().classes('w-full flex justify-between items-center p-2 bg-gray-800 rounded-lg mb-2'):
                    with ui.row().classes('gap-2 items-center'):
                        ui.button('Выбрать всё', on_click=lambda: ui.timer(0, lambda: set_all('aes', True), once=True)).props('outline color=white dense')
                        ui.button('Снять всё', on_click=lambda: ui.timer(0, lambda: set_all('aes', False), once=True)).props('outline color=white dense')
                        ui.toggle(['Все', 'Картинки', 'Видео'], value=state.aes_res_filter, on_change=apply_filter).classes('text-xs ml-2')
                        ui.button(icon='filter_alt', on_click=lambda: (setattr(state, 'show_phys_filters', not getattr(state, 'show_phys_filters', False)), aesthetic_gallery_ui.refresh())).props('flat color=gray dense').tooltip('Доп. фильтры')
                    with ui.row().classes('gap-2 items-center'):
                        ui.button('HTML Экспорт', icon='html', on_click=lambda: _spawn(export_html_action('aes'))).props('color=purple dense outline')
                        ui.button('Копировать ✔', icon='content_copy', on_click=lambda: _spawn(execute_batch('copy', 'aes', chk_prefix_aes.value))).props('color=yellow-800 dense')
                        ui.button('Переместить ✔', icon='drive_file_move', on_click=lambda: _spawn(execute_batch('move', 'aes', chk_prefix_aes.value))).props('color=red dense')
                        ui.button('УДАЛИТЬ ✔', icon='delete_forever', on_click=lambda: _spawn(delete_items([p for p, c in state.sel_aes.items() if c], 'aes'))).props('color=red-10 text-white dense')

                if getattr(state, 'show_phys_filters', False):
                    with ui.row().classes('w-full bg-gray-800/50 p-2 rounded-lg mb-2 items-end gap-4 border border-gray-700'):
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Разрешение (Max сторона, px):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.0f').bind_value(state, 'filter_min_res').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.0f').bind_value(state, 'filter_max_res').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Вес (МБ):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.1f').bind_value(state, 'filter_min_size').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.1f').bind_value(state, 'filter_max_size').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Ориентация:').classes('text-xs text-gray-400')
                            ui.select(['Любая', 'Горизонтальная', 'Вертикальная', 'Квадрат'], value='Любая').bind_value(state, 'filter_orientation').classes('w-full')
                        ui.button('Применить', on_click=aesthetic_gallery_ui.refresh).props('outline color=yellow-800').classes('h-[40px]')

                with ui.row().classes('w-full justify-center my-0 items-center gap-4'):
                    ui.button(icon='chevron_left', on_click=lambda: change_page(-1)).props('flat outline color=white')
                    ui.label(f'Страница {state.aes_page} из {total_pages}').classes('text-gray-300 font-bold')
                    ui.button(icon='chevron_right', on_click=lambda: change_page(1)).props('flat outline color=white')

            scroll_id = 'aes_scroll_area'
            with ui.column().classes('w-full flex-1 overflow-y-auto p-4 relative').props(f'id="{scroll_id}"'):
                start_idx = (state.aes_page - 1) * ITEMS_PER_PAGE
                page_items = filtered_results[start_idx : start_idx + ITEMS_PER_PAGE]
                all_paths =[p for a, p, m in filtered_results]
                _path_idx = {p: i for i, p in enumerate(all_paths)}

                if not page_items:
                    ui.label("Нет файлов, подходящих под выбранный фильтр.").classes("text-gray-400 m-4")

                with ui.grid(columns=int(state.grid_columns)).classes('w-full gap-6 pb-10'):
                    for avg_score, path, max_score in page_items:
                        safe_path = urllib.parse.quote(path)
                        global_index = _path_idx[path]
                        
                        with ui.card().classes('bg-gray-800 border border-gray-700 hover:border-yellow-500 transition-colors p-0 overflow-hidden relative'):
                            with ui.row().classes('absolute top-2 left-2 bg-black/60 rounded px-1 z-10'):
                                ui.checkbox().bind_value(state.sel_aes, path).on('click', lambda e, i=global_index, p=path: _dupes_shift_click(e, i, p, 'aes'),['shiftKey'])

                            if path.lower().endswith(SUPPORTED_VIDEOS):
                                ui.label('▶ ВИДЕО').classes('absolute top-2 right-2 bg-blue-600/90 text-white text-[10px] font-bold px-1.5 py-0.5 rounded z-10 pointer-events-none shadow')

                            with ui.context_menu():
                                ui.menu_item('Скопировать путь', on_click=lambda p=path: ui.clipboard.write(p))
                                ui.menu_item('Копировать картинку', on_click=lambda p=path: copy_image_to_clipboard(p))
                                ui.menu_item('Открыть папку', on_click=lambda p=path: reveal_file_native(p))
                                ui.separator()
                                ui.menu_item('Удалить файл (В корзину)', on_click=lambda p=path: _spawn(delete_items([p], 'aes'))).classes('text-red-400')

                            ui.image(f"/thumb/{safe_path}").classes('w-full aspect-square object-contain cursor-pointer bg-black').props('fit=contain loading="lazy"').on('click', lambda e, idx=global_index: open_media(idx, all_paths))
                            
                            with ui.row().classes('w-full justify-between items-center p-2'):
                                ui.label(f"★ {avg_score:.2f}").classes('text-yellow-400 font-bold text-lg')
                                if avg_score != max_score: ui.label(f"Пик: {max_score:.2f}").classes('text-xs text-gray-500')
                            ui.label(os.path.basename(path)).classes('text-xs text-gray-400 px-2 pb-2 truncate w-full').tooltip(path)

            ui.button(icon='keyboard_arrow_up', on_click=lambda: _fire_js(f'document.getElementById("{scroll_id}").scrollTo({{top: 0, behavior: "smooth"}})')).props('round color=yellow-800').classes('absolute bottom-6 right-6 z-50 shadow-lg').tooltip('Наверх')

    @ui.refreshable
    async def nsfw_gallery_ui():
        if not state.nsfw_results:
            ui.label("Здесь появятся результаты NSFW сканирования...").classes("text-gray-400 m-4")
            return
        
        await asyncio.sleep(0.001)

        filtered_results =[]
        for item in state.nsfw_results:
            p = item[1].lower()
            if state.nsfw_res_filter == 'Картинки' and not p.endswith(SUPPORTED_IMAGES): continue
            if state.nsfw_res_filter == 'Видео' and not p.endswith(SUPPORTED_VIDEOS): continue
            filtered_results.append(item)
            
        filtered_results = await apply_physical_filters_async(filtered_results)

        total_pages = max(1, (len(filtered_results) + ITEMS_PER_PAGE - 1) // ITEMS_PER_PAGE)
        if state.nsfw_page > total_pages: state.nsfw_page = 1

        def change_page(d):
            state.nsfw_page = max(1, min(total_pages, state.nsfw_page + d))
            nsfw_gallery_ui.refresh()

        def apply_filter(e):
            state.nsfw_res_filter = e.value
            state.nsfw_page = 1
            nsfw_gallery_ui.refresh()

        with ui.column().classes('w-full h-full flex flex-col p-0 m-0 gap-0 relative'):
            with ui.column().classes('w-full shrink-0 bg-gray-900 p-4 pb-2 border-b border-gray-800 z-20 gap-0 shadow-md'):
                with ui.row().classes('w-full flex justify-between items-center p-2 bg-gray-800 rounded-lg mb-2'):
                    with ui.row().classes('gap-2 items-center'):
                        ui.button('Выбрать всё', on_click=lambda: ui.timer(0, lambda: set_all('nsfw', True), once=True)).props('outline color=white dense')
                        ui.button('Снять всё', on_click=lambda: ui.timer(0, lambda: set_all('nsfw', False), once=True)).props('outline color=white dense')
                        ui.toggle(['Все', 'Картинки', 'Видео'], value=state.nsfw_res_filter, on_change=apply_filter).classes('text-xs ml-2')
                        ui.button(icon='filter_alt', on_click=lambda: (setattr(state, 'show_phys_filters', not getattr(state, 'show_phys_filters', False)), nsfw_gallery_ui.refresh())).props('flat color=gray dense').tooltip('Доп. фильтры')
                    with ui.row().classes('gap-2 items-center'):
                        ui.button('HTML Экспорт', icon='html', on_click=lambda: _spawn(export_html_action('nsfw'))).props('color=purple dense outline')
                        ui.button('Копировать ✔', icon='content_copy', on_click=lambda: _spawn(execute_batch('copy', 'nsfw', chk_prefix_nsfw.value))).props('color=red-800 dense')
                        ui.button('Переместить ✔', icon='drive_file_move', on_click=lambda: _spawn(execute_batch('move', 'nsfw', chk_prefix_nsfw.value))).props('color=red dense')
                        ui.button('УДАЛИТЬ ✔', icon='delete_forever', on_click=lambda: _spawn(delete_items([p for p, c in state.sel_nsfw.items() if c], 'nsfw'))).props('color=red-10 text-white dense')

                if getattr(state, 'show_phys_filters', False):
                    with ui.row().classes('w-full bg-gray-800/50 p-2 rounded-lg mb-2 items-end gap-4 border border-gray-700'):
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Разрешение (Max сторона, px):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.0f').bind_value(state, 'filter_min_res').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.0f').bind_value(state, 'filter_max_res').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Вес (МБ):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.1f').bind_value(state, 'filter_min_size').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.1f').bind_value(state, 'filter_max_size').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Ориентация:').classes('text-xs text-gray-400')
                            ui.select(['Любая', 'Горизонтальная', 'Вертикальная', 'Квадрат'], value='Любая').bind_value(state, 'filter_orientation').classes('w-full')
                        ui.button('Применить', on_click=nsfw_gallery_ui.refresh).props('outline color=red-800').classes('h-[40px]')

                with ui.row().classes('w-full justify-center my-0 items-center gap-4'):
                    ui.button(icon='chevron_left', on_click=lambda: change_page(-1)).props('flat outline color=white')
                    ui.label(f'Страница {state.nsfw_page} из {total_pages}').classes('text-gray-300 font-bold')
                    ui.button(icon='chevron_right', on_click=lambda: change_page(1)).props('flat outline color=white')

            scroll_id = 'nsfw_scroll_area'
            with ui.column().classes('w-full flex-1 overflow-y-auto p-4 relative').props(f'id="{scroll_id}"'):
                start_idx = (state.nsfw_page - 1) * ITEMS_PER_PAGE
                page_items = filtered_results[start_idx : start_idx + ITEMS_PER_PAGE]
                all_paths =[p for d, p, l, dt in filtered_results]
                _path_idx = {p: i for i, p in enumerate(all_paths)}

                if not page_items:
                    ui.label("Нет файлов, подходящих под выбранный фильтр.").classes("text-gray-400 m-4")

                with ui.grid(columns=int(state.grid_columns)).classes('w-full gap-6 pb-10'):
                    for danger_score, path, top_label, details in page_items:
                        safe_path = urllib.parse.quote(path)
                        global_index = _path_idx[path]
                        
                        with ui.card().classes('bg-gray-800 border border-gray-700 hover:border-red-500 transition-colors p-0 overflow-hidden relative'):
                            with ui.row().classes('absolute top-2 left-2 bg-black/60 rounded px-1 z-10'):
                                ui.checkbox().bind_value(state.sel_nsfw, path).on('click', lambda e, i=global_index, p=path: _dupes_shift_click(e, i, p, 'nsfw'), ['shiftKey'])

                            if path.lower().endswith(SUPPORTED_VIDEOS):
                                ui.label('▶ ВИДЕО').classes('absolute top-2 right-2 bg-blue-600/90 text-white text-[10px] font-bold px-1.5 py-0.5 rounded z-10 pointer-events-none shadow')

                            with ui.context_menu():
                                ui.menu_item('Скопировать путь', on_click=lambda p=path: ui.clipboard.write(p))
                                ui.menu_item('Копировать картинку', on_click=lambda p=path: copy_image_to_clipboard(p))
                                ui.menu_item('Открыть папку', on_click=lambda p=path: reveal_file_native(p))
                                ui.separator()
                                ui.menu_item('Удалить файл (В корзину)', on_click=lambda p=path: _spawn(delete_items([p], 'nsfw'))).classes('text-red-400')

                            ui.image(f"/thumb/{safe_path}").classes('w-full aspect-square object-contain cursor-pointer bg-black').props('fit=contain loading="lazy"').on('click', lambda e, idx=global_index: open_media(idx, all_paths))
                            
                            with ui.row().classes('w-full justify-between items-center p-2'):
                                ui.label(f"🚨 {danger_score*100:.1f}%").classes('text-red-500 font-bold text-lg')
                                ui.button(icon='troubleshoot', on_click=lambda p=path, d=details: show_nsfw_debug(p, d)).props('flat round dense color=white').tooltip('Детальный разбор категорий')
                                
                            ui.label(top_label.upper()).classes('text-xs text-gray-400 font-bold px-2')
                            ui.label(os.path.basename(path)).classes('text-xs text-gray-400 px-2 pb-2 truncate w-full').tooltip(path)

            ui.button(icon='keyboard_arrow_up', on_click=lambda: _fire_js(f'document.getElementById("{scroll_id}").scrollTo({{top: 0, behavior: "smooth"}})')).props('round color=red-800').classes('absolute bottom-6 right-6 z-50 shadow-lg').tooltip('Наверх')

    @ui.refreshable
    async def face_gallery_ui():
        if not state.face_results:
            ui.label("Здесь появятся найденные фотографии с искомым лицом...").classes("text-gray-400 m-4")
            return
        
        await asyncio.sleep(0.001)

        filtered_results =[]
        for item in state.face_results:
            p = item[1].lower()
            if state.face_res_filter == 'Картинки' and not p.endswith(SUPPORTED_IMAGES): continue
            if state.face_res_filter == 'Видео' and not p.endswith(SUPPORTED_VIDEOS): continue
            filtered_results.append(item)
            
        filtered_results = await apply_physical_filters_async(filtered_results)

        total_pages = max(1, (len(filtered_results) + ITEMS_PER_PAGE - 1) // ITEMS_PER_PAGE)
        if state.face_page > total_pages: state.face_page = 1

        def change_page(d):
            state.face_page = max(1, min(total_pages, state.face_page + d))
            face_gallery_ui.refresh()

        def apply_filter(e):
            state.face_res_filter = e.value
            state.face_page = 1
            face_gallery_ui.refresh()

        with ui.column().classes('w-full h-full flex flex-col p-0 m-0 gap-0 relative'):
            with ui.column().classes('w-full shrink-0 bg-gray-900 p-4 pb-2 border-b border-gray-800 z-20 gap-0 shadow-md'):
                with ui.row().classes('w-full flex justify-between items-center p-2 bg-gray-800 rounded-lg mb-2'):
                    with ui.row().classes('gap-2 items-center'):
                        ui.button('Выбрать всё', on_click=lambda: ui.timer(0, lambda: set_all('face', True), once=True)).props('outline color=white dense')
                        ui.button('Снять всё', on_click=lambda: ui.timer(0, lambda: set_all('face', False), once=True)).props('outline color=white dense')
                        ui.toggle(['Все', 'Картинки', 'Видео'], value=state.face_res_filter, on_change=apply_filter).classes('text-xs ml-2')
                        ui.button(icon='filter_alt', on_click=lambda: (setattr(state, 'show_phys_filters', not getattr(state, 'show_phys_filters', False)), face_gallery_ui.refresh())).props('flat color=gray dense').tooltip('Доп. фильтры')
                    with ui.row().classes('gap-2 items-center'):
                        ui.button('HTML Экспорт', icon='html', on_click=lambda: _spawn(export_html_action('face'))).props('color=purple dense outline')
                        ui.button('Копировать ✔', icon='content_copy', on_click=lambda: _spawn(execute_batch('copy', 'face', chk_prefix_face.value))).props('color=teal-800 dense')
                        ui.button('Переместить ✔', icon='drive_file_move', on_click=lambda: _spawn(execute_batch('move', 'face', chk_prefix_face.value))).props('color=red dense')
                        ui.button('УДАЛИТЬ ✔', icon='delete_forever', on_click=lambda: _spawn(delete_items([p for p, c in state.sel_face.items() if c], 'face'))).props('color=red-10 text-white dense')

                if getattr(state, 'show_phys_filters', False):
                    with ui.row().classes('w-full bg-gray-800/50 p-2 rounded-lg mb-2 items-end gap-4 border border-gray-700'):
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Разрешение (Max сторона, px):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.0f').bind_value(state, 'filter_min_res').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.0f').bind_value(state, 'filter_max_res').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Вес (МБ):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.1f').bind_value(state, 'filter_min_size').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.1f').bind_value(state, 'filter_max_size').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Ориентация:').classes('text-xs text-gray-400')
                            ui.select(['Любая', 'Горизонтальная', 'Вертикальная', 'Квадрат'], value='Любая').bind_value(state, 'filter_orientation').classes('w-full')
                        ui.button('Применить', on_click=face_gallery_ui.refresh).props('outline color=teal-800').classes('h-[40px]')

                with ui.row().classes('w-full justify-center my-0 items-center gap-4'):
                    ui.button(icon='chevron_left', on_click=lambda: change_page(-1)).props('flat outline color=white')
                    ui.label(f'Страница {state.face_page} из {total_pages}').classes('text-gray-300 font-bold')
                    ui.button(icon='chevron_right', on_click=lambda: change_page(1)).props('flat outline color=white')

            scroll_id = 'face_scroll_area'
            with ui.column().classes('w-full flex-1 overflow-y-auto p-4 relative').props(f'id="{scroll_id}"'):
                start_idx = (state.face_page - 1) * ITEMS_PER_PAGE
                page_items = filtered_results[start_idx : start_idx + ITEMS_PER_PAGE]
                all_paths =[p for s, p in filtered_results]
                _path_idx = {p: i for i, p in enumerate(all_paths)}

                if not page_items:
                    ui.label("Нет файлов, подходящих под выбранный фильтр.").classes("text-gray-400 m-4")

                with ui.grid(columns=int(state.grid_columns)).classes('w-full gap-6 pb-10'):
                    for sim_score, path in page_items:
                        safe_path = urllib.parse.quote(path)
                        global_index = _path_idx[path]
                        
                        with ui.card().classes('bg-gray-800 border border-gray-700 hover:border-teal-500 transition-colors p-0 overflow-hidden relative'):
                            with ui.row().classes('absolute top-2 left-2 bg-black/60 rounded px-1 z-10'):
                                ui.checkbox().bind_value(state.sel_face, path).on('click', lambda e, i=global_index, p=path: _dupes_shift_click(e, i, p, 'face'),['shiftKey'])

                            if path.lower().endswith(SUPPORTED_VIDEOS):
                                ui.label('▶ ВИДЕО').classes('absolute top-2 right-2 bg-blue-600/90 text-white text-[10px] font-bold px-1.5 py-0.5 rounded z-10 pointer-events-none shadow')

                            with ui.context_menu():
                                ui.menu_item('Скопировать путь', on_click=lambda p=path: ui.clipboard.write(p))
                                ui.menu_item('Копировать картинку', on_click=lambda p=path: copy_image_to_clipboard(p))
                                ui.menu_item('Открыть папку', on_click=lambda p=path: reveal_file_native(p))
                                ui.separator()
                                ui.menu_item('Удалить файл (В корзину)', on_click=lambda p=path: _spawn(delete_items([p], 'face'))).classes('text-red-400')

                            ui.image(f"/thumb/{safe_path}").classes('w-full aspect-square object-contain cursor-pointer bg-black').props('fit=contain loading="lazy"').on('click', lambda e, idx=global_index: open_media(idx, all_paths))
                            
                            with ui.row().classes('w-full justify-between items-center p-2 bg-gray-800'):
                                ui.label(f"Сходство: {sim_score*100:.1f}%").classes('text-teal-400 font-bold text-sm')
                                ui.button(icon='folder', on_click=lambda p=path: reveal_file_native(p)).props('flat round dense color=white')
                            ui.label(os.path.basename(path)).classes('text-xs text-gray-400 px-2 pb-2 truncate w-full').tooltip(path)

            ui.button(icon='keyboard_arrow_up', on_click=lambda: _fire_js(f'document.getElementById("{scroll_id}").scrollTo({{top: 0, behavior: "smooth"}})')).props('round color=teal-800').classes('absolute bottom-6 right-6 z-50 shadow-lg').tooltip('Наверх')

    # --- КОМПОНЕНТ «ПЕРСОНАЖИ»: уникальные персонажи / датасеты / клипы ---
    def _chars_selected_clusters():
        sel = state.sel_characters
        return [c for c in state.characters_result if sel.get(str(c['id']))]

    def _chars_set_all(value):
        for k in list(state.sel_characters):
            state.sel_characters[k] = value
        characters_gallery_ui.refresh()

    def _chars_cfg():
        """Снимок настроек вкладки — передаётся в воркеры (поток читает его целиком)."""
        return {
            'project': state.chars_project_dir.strip(),
            'video': state.chars_video.strip(),
            'interval': max(0.05, float(state.chars_interval)),
            'range_start': state.chars_range_start.strip(),
            'range_end': state.chars_range_end.strip(),
            'eps': float(state.chars_eps),
            'min_samples': max(1, int(state.chars_min_samples)),
            'det_thresh': float(state.chars_det_thresh),
            'stride': max(1, int(state.chars_stride)),
            'use_cache': True,
            'clip_min_sec': float(state.chars_clip_min_sec),
            'clip_gap_sec': float(state.chars_clip_gap_sec),
            'clip_pad_sec': float(state.chars_clip_pad_sec),
            'clip_max': int(state.chars_clip_max),
            'crop_pad_pct': float(state.chars_crop_pad_pct),
            'crop_transparent': bool(state.chars_crop_transparent),
        }

    def _chars_save_settings():
        save_config({
            'chars_project_dir': state.chars_project_dir.strip(),
            'chars_video': state.chars_video.strip(),
            'chars_interval': state.chars_interval,
            'chars_range_start': state.chars_range_start.strip(),
            'chars_range_end': state.chars_range_end.strip(),
            'chars_eps': state.chars_eps,
            'chars_min_samples': state.chars_min_samples,
            'chars_det_thresh': state.chars_det_thresh,
            'chars_stride': state.chars_stride,
            'chars_clip_min_sec': state.chars_clip_min_sec,
            'chars_clip_gap_sec': state.chars_clip_gap_sec,
            'chars_clip_pad_sec': state.chars_clip_pad_sec,
            'chars_clip_max': state.chars_clip_max,
            'chars_crop_pad_pct': state.chars_crop_pad_pct,
            'chars_crop_transparent': state.chars_crop_transparent,
            'ffmpeg_path': state.chars_ffmpeg,
        })

    def _chars_validate(cfgd, need_video, need_project):
        if need_project:
            if not cfgd['project']:
                ui.notify('Укажите папку проекта', type='warning')
                return False
            os.makedirs(cfgd['project'], exist_ok=True)
        if need_video and (not cfgd['video'] or not os.path.isfile(cfgd['video'])):
            ui.notify('Укажите существующий файл видео', type='warning')
            return False
        return True

    # --- Этапы пайплайна (синхронные функции для run.io_bound) ---

    def _chars_stage_frames(cfgd, ff, force=False):
        t0 = time.time()
        res = _chars_extract_frames(cfgd['video'], cfgd['project'], cfgd['interval'],
                                    cfgd['range_start'], cfgd['range_end'], ff, force=force)
        _bench_line('Chars', 'извлечение кадров',
                    res[0] if isinstance(res, tuple) else len(res), 'кадров', t0)
        return res

    def _chars_stage_chars(cfgd):
        dirs = _chars_project_dirs(cfgd['project'])
        frames_dir = dirs['frames']
        if not os.path.isdir(frames_dir) or not any(
                f.lower().endswith(SUPPORTED_IMAGES) for f in os.listdir(frames_dir)):
            raise Exception('Кадров нет — сначала выполните этап «Извлечь кадры»')
        t0 = time.time()
        res = _api_characters_analyze(
            frames_dir, cfgd['eps'], cfgd['min_samples'], cfgd['det_thresh'], 0,
            dirs['crops'], stride=cfgd['stride'],
            cache_dir=cfgd['project'] if cfgd['use_cache'] else None,
            cache_key=_chars_cache_key(cfgd['video'], cfgd['interval'], cfgd['stride'],
                                       cfgd['range_start'], cfgd['range_end'], 0),
            frame_offset=float(cfgd['range_start'] or 0),
            frame_interval=cfgd['interval'])
        try:
            _n_chars = len(res['clusters'])
        except Exception:
            _n_chars = 1
        _bench_line('Chars', 'анализ персонажей', _n_chars, 'персонажей', t0)
        return res

    def _chars_stage_datasets(cfgd, clusters):
        dest_root = _chars_project_dirs(cfgd['project'])['datasets']
        os.makedirs(dest_root, exist_ok=True)
        _chars_clear_char_subdirs(dest_root)
        t0 = time.time()
        res = _chars_datasets_worker(clusters, dest_root,
                                     sort_similarity=state.chars_ds_sort_similarity)
        _bench_line('Chars', 'сбор датасетов', res if isinstance(res, int) else 0, 'файлов', t0)
        return res

    def _chars_stage_clips(cfgd, ff, clusters):
        clips_root = _chars_project_dirs(cfgd['project'])['clips']
        os.makedirs(clips_root, exist_ok=True)
        # Готовые части не перезаписываются: прерванный прогон продолжается
        # Только части; склейка в full.mp4 — отдельная кнопка «🔗 Склеить»
        t0 = time.time()
        res = _chars_clips_worker(clusters, cfgd['video'], clips_root, ff, cfgd)
        _bench_line('Chars', 'нарезка клипов',
                    len(res) if isinstance(res, (list, tuple)) else 1, 'клипов', t0)
        return res

    def _chars_stage_crops(cfgd, clusters):
        """Auto-crop of selected characters via SAM 2.1 point prompts.

        Re-runs the cached detection analysis (fractions of a second) to get
        the per-frame face list the SAM prompts are built from.
        """
        project = cfgd['project']
        crops_root = _chars_project_dirs(project)['crops']
        os.makedirs(crops_root, exist_ok=True)
        ana = _chars_stage_chars(cfgd)
        by_id = {c['id']: c for c in ana['clusters']}
        selected = [by_id[c['id']] for c in clusters if c['id'] in by_id]
        if not selected:
            raise Exception('Выбранные персонажи не найдены — перезапустите этап «Персонажи»')
        t0 = time.time()
        datasets = _chars_crops_worker(selected, ana, crops_root,
                                       float(cfgd.get('crop_pad_pct', 5.0)) / 100.0,
                                       bool(cfgd.get('crop_transparent', False)))
        try:
            _n_crops = sum(len(d['files']) for d in datasets)
        except Exception:
            _n_crops = len(datasets) if isinstance(datasets, (list, tuple)) else 0
        _bench_line('Chars', 'автокроп SAM 2.1', _n_crops, 'кропов', t0)
        return {'crops_root': crops_root, 'total_characters': len(ana['clusters']),
                'datasets': datasets}

    def _chars_open_crops(cid):
        """Open the character's crops folder (<project>/crops/character_NN)."""
        project = state.chars_project_dir.strip()
        folder = ''
        if project:
            folder = os.path.join(_chars_project_dirs(project)['crops'], f'character_{int(cid):02d}')
        if folder and os.path.isdir(folder):
            open_folder_native(folder)
        else:
            ui.notify('Папка кропов не найдена — запустите «✂️ Кроп»', type='warning')

    def _chars_clear_char_subdirs(root):
        """Удаляет character_* подпапки — производные данные предыдущего прогона."""
        try:
            for name in os.listdir(root):
                if name.startswith('character_') and os.path.isdir(os.path.join(root, name)):
                    shutil.rmtree(os.path.join(root, name), ignore_errors=True)
        except OSError:
            pass

    # --- Запуски этапов из UI ---

    async def run_chars_stage_frames():
        cfgd = _chars_cfg()
        if not _chars_validate(cfgd, True, True):
            return
        ff = _chars_ffmpeg_path()
        if not ff:
            ui.notify('ffmpeg не найден — укажите путь в панели', type='negative')
            return
        _chars_save_settings()
        marker = _chars_marker_read(cfgd['project'])
        if marker and marker.get('video_hash') != _chars_video_fingerprint(cfgd['video']):
            _chars_show_switch_dialog(marker, cfgd)
            return
        state.is_processing = True
        search_engine.cancel_flag = False
        state.status_text = 'Датасеты: извлечение кадров...'
        try:
            count, skipped = await run.io_bound(_chars_stage_frames, cfgd, ff, False)
            state.add_log(f'[Датасеты] ✅ Кадры: {count} файлов (пропуск: {"да" if skipped else "нет"})')
            ui.notify(f'Кадры: {count}', type='positive')
        except Exception as e:
            state.add_log(f'[Датасеты] ❌ Кадры: {e}')
            ui.notify(f'Ошибка извлечения кадров: {e}', type='negative')
        finally:
            state.is_processing = False
            state.progress = 1.0
            state.status_text = 'Готово'

    async def run_chars_stage_chars():
        cfgd = _chars_cfg()
        if not _chars_validate(cfgd, True, True):
            return
        _chars_save_settings()
        state.is_processing = True
        search_engine.cancel_flag = False
        state.status_text = 'Датасеты: поиск персонажей...'
        try:
            ana = await run.io_bound(_chars_stage_chars, cfgd)
            state.characters_result = ana['clusters']
            state.sel_characters = {str(c['id']): False for c in ana['clusters']}
            state.add_log(f"[Датасеты] ✅ Найдено персонажей: {len(ana['clusters'])} "
                          f"(лиц {len(ana['faces'])}, шум {ana['noise']})")
            ui.notify(f'Персонажей: {len(ana["clusters"])}', type='positive')
        except Exception as e:
            state.add_log(f'[Датасеты] ❌ Персонажи: {e}')
            ui.notify(f'Ошибка поиска персонажей: {e}', type='negative')
        finally:
            state.is_processing = False
            state.progress = 1.0
            state.status_text = 'Готово'
            characters_gallery_ui.refresh()

    async def run_chars_stage_datasets():
        cfgd = _chars_cfg()
        clusters = _chars_selected_clusters()
        if not clusters:
            ui.notify('Выберите персонажей в галерее', type='warning')
            return
        _chars_save_settings()
        state.is_processing = True
        search_engine.cancel_flag = False
        state.status_text = 'Датасеты: сборка датасетов...'
        try:
            total = await run.io_bound(_chars_stage_datasets, cfgd, clusters)
            state.add_log(f'[Датасеты] ✅ Датасеты: {len(clusters)} перс., {total} кадров')
            ui.notify(f'Датасеты: {len(clusters)} перс., {total} кадров', type='positive')
        except Exception as e:
            state.add_log(f'[Датасеты] ❌ Датасеты: {e}')
            ui.notify(f'Ошибка датасетов: {e}', type='negative')
        finally:
            state.is_processing = False
            state.progress = 1.0
            state.status_text = 'Готово'
            characters_gallery_ui.refresh()

    async def run_chars_stage_clips():
        cfgd = _chars_cfg()
        clusters = _chars_selected_clusters()
        if not clusters:
            ui.notify('Выберите персонажей в галерее', type='warning')
            return
        ff = _chars_ffmpeg_path()
        if not ff:
            ui.notify('ffmpeg не найден — укажите путь в панели', type='negative')
            return
        _chars_save_settings()
        state.is_processing = True
        search_engine.cancel_flag = False
        state.status_text = 'Датасеты: нарезка клипов...'
        try:
            made = await run.io_bound(_chars_stage_clips, cfgd, ff, clusters)
            state.add_log(f'[Датасеты] ✅ Клипы: {made} файлов')
            ui.notify(f'Клипы: {made}', type='positive')
        except Exception as e:
            state.add_log(f'[Датасеты] ❌ Клипы: {e}')
            ui.notify(f'Ошибка клипов: {e}', type='negative')
        finally:
            state.is_processing = False
            state.progress = 1.0
            state.status_text = 'Готово'
            characters_gallery_ui.refresh()

    async def run_chars_stage_crops():
        cfgd = _chars_cfg()
        clusters = _chars_selected_clusters()
        if not clusters:
            ui.notify('Выберите персонажей в галерее', type='warning')
            return
        if not _chars_validate(cfgd, True, True):
            return
        _chars_save_settings()
        state.is_processing = True
        search_engine.cancel_flag = False
        state.status_text = 'Датасеты: автокроп персонажей (SAM 2.1)...'
        try:
            result = await run.io_bound(_chars_stage_crops, cfgd, clusters)
            state.crops_result = result
            n_files = sum(len(d.get('files') or []) for d in result['datasets'])
            state.add_log(f'[Датасеты] ✅ Кропы: {len(result["datasets"])} перс., {n_files} крапов -> {result["crops_root"]}')
            ui.notify(f'Кропы: {n_files}', type='positive')
        except Exception as e:
            state.add_log(f'[Датасеты] ❌ Кропы: {e}')
            ui.notify(f'Ошибка автокропа: {e}', type='negative')
        finally:
            state.is_processing = False
            state.progress = 1.0
            state.status_text = 'Готово'
            characters_gallery_ui.refresh()

    async def run_chars_concat():
        clusters = _chars_selected_clusters()
        if not clusters:
            ui.notify('Выберите персонажей в галерее', type='warning')
            return
        clips_root = _chars_project_dirs(state.chars_project_dir.strip())['clips']
        ff = _chars_ffmpeg_path()
        if not ff:
            ui.notify('ffmpeg не найден', type='negative')
            return
        state.is_processing = True
        try:
            done = await run.io_bound(_chars_concat_worker, clusters, clips_root, ff)
            ui.notify(f'Склеено: {done}', type='positive')
        except Exception as e:
            ui.notify(f'Ошибка склейки: {e}', type='negative')
        finally:
            state.is_processing = False
            state.progress = 1.0
            state.status_text = 'Готово'

    # --- Диалог подтверждения при смене видео в том же проекте ---

    def _chars_show_switch_dialog(marker, cfgd):
        old_title = marker.get('video_title') or marker.get('video_path') or 'другого видео'
        new_title = os.path.splitext(os.path.basename(cfgd['video']))[0]
        project = cfgd['project']
        stem = os.path.splitext(os.path.basename(cfgd['video']))[0]
        parent = os.path.dirname(project.rstrip('\\/')) or '.'
        cand = os.path.join(parent, stem)
        if os.path.exists(cand):
            cand = project.rstrip('\\/') + '_' + stem
        dirs = _chars_project_dirs(project)
        n_frames = 0
        if os.path.isdir(dirs['frames']):
            n_frames = len([f for f in os.listdir(dirs['frames'])
                            if f.lower().endswith(SUPPORTED_IMAGES)])
        with ui.dialog() as dlg, ui.card().classes('bg-gray-900 text-white border border-gray-700 p-5 w-[620px] max-w-full'):
            ui.label('⚠ В папке проекта — другое видео').classes('text-lg font-bold text-amber-300')
            ui.label(
                f'Папка проекта «{project}» уже содержит результаты другого видео:\n'
                f'«{old_title}».\n\n'
                f'Текущее видео: «{new_title}».\n'
                f'В папке: {n_frames} кадров предыдущего прогона.\n\n'
                f'Если продолжить здесь, датасеты и клипы разных видео перемешаются '
                f'в одних подпапках.').classes('text-sm text-gray-300 whitespace-pre-line')
            new_path = ui.input('Новая папка для этого видео', value=cand).classes('w-full')
            with ui.row().classes('w-full justify-end gap-2 mt-3'):
                ui.button('Отмена', on_click=dlg.close).props('flat color=gray-400')

                def _clear_here():
                    for key in ('frames', 'crops', 'datasets', 'clips'):
                        _chars_clear_dir(dirs[key])
                    for f in (dirs['cache_json'], dirs['cache_npz']):
                        try:
                            os.remove(f)
                        except OSError:
                            pass
                    state.add_log(f'[Датасеты] 🧹 Папка проекта очищена от «{old_title}» ({n_frames} кадров)')
                    dlg.close()
                    _spawn(run_chars_stage_frames())

                def _use_new_folder():
                    newp = (new_path.value or '').strip()
                    if not newp:
                        ui.notify('Укажите путь новой папки', type='warning')
                        return
                    state.chars_project_dir = newp
                    if state.chars_project_input is not None:
                        state.chars_project_input.value = newp
                    _chars_save_settings()
                    state.add_log(f'[Датасеты] Папка проекта переключена на «{newp}»')
                    dlg.close()
                    _spawn(run_chars_stage_frames())

                ui.button('Очистить и обработать здесь', on_click=_clear_here).props('color=orange-800 dense')
                ui.button('Новая папка для этого видео', on_click=_use_new_folder).props('color=teal-700 dense')
        dlg.open()

    def pick_video_file_native():
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.attributes('-topmost', True); root.withdraw()
        f = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mkv *.webm *.mov *.avi *.m4v")])
        root.destroy(); return f

    async def pick_video_file(inp):
        f = await run.io_bound(pick_video_file_native)
        if f: inp.value = f

    def pick_ffmpeg_file_native():
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.attributes('-topmost', True); root.withdraw()
        f = filedialog.askopenfilename(filetypes=[("ffmpeg", "ffmpeg.exe"), ("Все файлы", "*.*")])
        root.destroy(); return f

    async def pick_ffmpeg_file(inp):
        f = await run.io_bound(pick_ffmpeg_file_native)
        if f: inp.value = f

    @ui.refreshable
    def characters_gallery_ui():
        # Тело синхронное (без await внутри): параллельные refresh() не должны
        # интерливинчиться и удваивать галерею в панели
        if not state.characters_result:
            ui.label("Запустите пайплайн (этап «Unique-персонажи») — здесь появятся карточки персонажей...").classes("text-gray-400 m-4")
            return
        clusters = state.characters_result
        sel = state.sel_characters
        n_sel = sum(1 for v in sel.values() if v)
        # Crop counters from the last «✂️ Кроп» run (shared state.crops_result)
        crops_by_id = {}
        for _d in ((state.crops_result or {}).get('datasets') or []):
            try:
                crops_by_id[int(_d.get('id'))] = _d
            except (TypeError, ValueError):
                pass
        with ui.column().classes('w-full h-full flex flex-col p-0 m-0 gap-0 relative'):
            with ui.column().classes('w-full shrink-0 bg-gray-900 p-4 pb-2 border-b border-gray-800 z-20 gap-0 shadow-md'):
                with ui.row().classes('w-full flex justify-between items-center p-2 bg-gray-800 rounded-lg'):
                    with ui.row().classes('gap-2 items-center'):
                        ui.label(f'Персонажей: {len(clusters)}').classes('text-teal-300 font-bold text-sm')
                        ui.button('Выбрать всё', on_click=lambda: ui.timer(0, lambda: _chars_set_all(True), once=True)).props('outline color=white dense').tooltip('Отметить всех персонажей — попадут в датасеты и клипы')
                        ui.button('Снять всё', on_click=lambda: ui.timer(0, lambda: _chars_set_all(False), once=True)).props('outline color=white dense').tooltip('Убрать отметки со всех персонажей')
                        ui.label(f'Выбрано: {n_sel}').classes('text-gray-300 text-xs ml-2')
                    with ui.row().classes('gap-2 items-center'):
                        ui.checkbox('По сходству').bind_value(state, 'chars_ds_sort_similarity').props('dense color=teal').tooltip('Сортировать кадры датасета по сходству персонажу: первый файл — самое похожее лицо, далее по убыванию (префиксы 0001_, 0002_...). Выключено — старый порядок по номерам кадров')
                        ui.button('✂️ Кроп', icon='content_cut', on_click=lambda: _spawn(run_chars_stage_crops())).props('color=pink-800 dense').tooltip('Нарезать крапы отмеченных персонажей по маскам SAM 2.1 (точечные промпты): паддинг и прозрачный фон — в группе «✂️ Кроп»')
                        ui.button('📦 Датасеты', icon='inventory', on_click=lambda: _spawn(run_chars_stage_datasets())).props('color=teal-800 dense').tooltip('Скопировать кадры отмеченных персонажей в подпапки проекта/datasets')
                        ui.button('🎬 Нарезать клипы', icon='movie_edit', on_click=lambda: _spawn(run_chars_stage_clips())).props('color=orange-800 dense').tooltip('Нарезать клипы для отмеченных персонажей по настройкам «Нарезка клипов»')
                        ui.button('🔗 Склеить', icon='call_merge', on_click=lambda: _spawn(run_chars_concat())).props('color=purple-800 dense outline').tooltip('Склеить части клипов в один файл на персонажа (без пережатия)')
            with ui.column().classes('w-full flex-1 overflow-y-auto p-4'):
                with ui.grid(columns=int(state.grid_columns)).classes('w-full gap-6 pb-10'):
                    for c in clusters:
                        cid = c['id']
                        crop = c.get('crop') or ''
                        n_crops = len((crops_by_id.get(cid) or {}).get('files') or [])
                        safe_crop = urllib.parse.quote(crop) if crop else ''
                        tr = c.get('time_range_sec') or [0, 0]
                        first_frame = (c.get('all_frames') or [''])[0]
                        with ui.card().classes('bg-gray-800 border border-gray-700 hover:border-teal-500 transition-colors p-0 overflow-hidden relative'):
                            with ui.row().classes('absolute top-2 left-2 bg-black/60 rounded px-1 z-10'):
                                ui.checkbox().bind_value(state.sel_characters, str(cid))
                            with ui.context_menu():
                                ui.menu_item('Открыть папку крапа', on_click=lambda p=crop: reveal_file_native(p) if p else None)
                                ui.menu_item('Открыть папку кадров', on_click=lambda p=first_frame: reveal_file_native(p) if p else None)
                                ui.menu_item('Копировать путь крапа', on_click=lambda p=crop: ui.clipboard.write(p) if p else None)
                            if crop:
                                ui.image(f"/thumb/{safe_crop}").classes('w-full aspect-square object-contain cursor-pointer bg-black').props('fit=contain loading="lazy"')
                            else:
                                ui.label('Нет крапа').classes('w-full aspect-square flex items-center justify-center text-gray-500 bg-black')
                            with ui.column().classes('w-full p-2 bg-gray-800 gap-1'):
                                ui.label(f'Персонаж {cid}').classes('text-teal-300 font-bold text-sm')
                                ui.label(f"Лиц: {c['faces']} · Кадров: {c['frames']} · Кропов: {n_crops}").classes('text-gray-300 text-xs')
                                ui.label(f'Сек: {tr[0]}–{tr[1]}').classes('text-gray-400 text-xs')
                                with ui.row().classes('w-full justify-end gap-1'):
                                    ui.button('📂', on_click=lambda cid=cid: _chars_open_crops(cid)).props('flat round dense color=white').tooltip('Папка кропов персонажа (последний прогон «✂️ Кроп»)')
                                    ui.button(icon='folder', on_click=lambda p=crop: reveal_file_native(p) if p else None).props('flat round dense color=white').tooltip('Папка крапа')
                                    ui.button(icon='video_library', on_click=lambda p=first_frame: reveal_file_native(p) if p else None).props('flat round dense color=white').tooltip('Папка кадров')

    # --- КОМПОНЕНТ ГАЛЕРЕИ ТЕГОВ ---
    @ui.refreshable
    async def tags_gallery_ui():
        if not state.tags_results:
            ui.label("Здесь появятся картинки, подходящие под выбранные теги...").classes("text-gray-400 m-4")
            return
        
        await asyncio.sleep(0.001)

        filtered_results =[]
        for item in state.tags_results:
            p = item[1].lower()
            if state.tags_res_filter == 'Картинки' and not p.endswith(SUPPORTED_IMAGES): continue
            if state.tags_res_filter == 'Видео' and not p.endswith(SUPPORTED_VIDEOS): continue
            filtered_results.append(item)
            
        filtered_results = await apply_physical_filters_async(filtered_results)

        total_pages = max(1, (len(filtered_results) + ITEMS_PER_PAGE - 1) // ITEMS_PER_PAGE)
        if state.tags_page > total_pages: state.tags_page = 1

        def change_page(d):
            state.tags_page = max(1, min(total_pages, state.tags_page + d))
            tags_gallery_ui.refresh()

        def apply_filter(e):
            state.tags_res_filter = e.value
            state.tags_page = 1
            tags_gallery_ui.refresh()

        with ui.column().classes('w-full h-full flex flex-col p-0 m-0 gap-0 relative'):
            with ui.column().classes('w-full shrink-0 bg-gray-900 p-4 pb-2 border-b border-gray-800 z-20 gap-0 shadow-md'):
                with ui.row().classes('w-full flex justify-between items-center p-2 bg-gray-800 rounded-lg mb-2'):
                    with ui.row().classes('gap-2 items-center'):
                        ui.button('Выбрать всё', on_click=lambda: ui.timer(0, lambda: set_all('tags', True), once=True)).props('outline color=white dense')
                        ui.button('Снять всё', on_click=lambda: ui.timer(0, lambda: set_all('tags', False), once=True)).props('outline color=white dense')
                        ui.toggle(['Все', 'Картинки', 'Видео'], value=state.tags_res_filter, on_change=apply_filter).classes('text-xs ml-2')
                        ui.button(icon='filter_alt', on_click=lambda: (setattr(state, 'show_phys_filters', not getattr(state, 'show_phys_filters', False)), tags_gallery_ui.refresh())).props('flat color=gray dense').tooltip('Доп. фильтры')
                    with ui.row().classes('gap-2 items-center'):
                        # Новые кнопки экспорта TXT
                        ui.button('TXT (Рядом) ✔', icon='description', on_click=lambda: _spawn(execute_batch('export_txt_inplace', 'tags', False, True, tags_threshold.value))).props('color=pink-900 dense').tooltip('Сохранить .txt файлы с тегами в ту же папку к оригиналам')
                        ui.button('TXT (В папку) ✔', icon='folder_copy', on_click=lambda: _spawn(execute_batch('export_txt', 'tags', False, True, tags_threshold.value))).props('color=pink-800 dense').tooltip('Сохранить ТОЛЬКО .txt файлы в отдельную папку (удобно для датасетов)')
                        
                        ui.button('Копировать ✔', icon='content_copy', on_click=lambda: _spawn(execute_batch('copy', 'tags', False, chk_txt_tags.value, tags_threshold.value))).props('color=blue-800 dense outline').tooltip('Копировать картинки (и .txt, если стоит галочка ниже)')
                        ui.button('Переместить ✔', icon='drive_file_move', on_click=lambda: _spawn(execute_batch('move', 'tags', False, chk_txt_tags.value, tags_threshold.value))).props('color=red dense outline')
                        ui.button('УДАЛИТЬ ✔', icon='delete_forever', on_click=lambda: _spawn(delete_items([p for p, c in state.sel_tags.items() if c], 'tags'))).props('color=red-10 text-white dense')

                if getattr(state, 'show_phys_filters', False):
                    with ui.row().classes('w-full bg-gray-800/50 p-2 rounded-lg mb-2 items-end gap-4 border border-gray-700'):
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Разрешение (Max сторона, px):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.0f').bind_value(state, 'filter_min_res').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.0f').bind_value(state, 'filter_max_res').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Вес (МБ):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.1f').bind_value(state, 'filter_min_size').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.1f').bind_value(state, 'filter_max_size').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Ориентация:').classes('text-xs text-gray-400')
                            ui.select(['Любая', 'Горизонтальная', 'Вертикальная', 'Квадрат'], value='Любая').bind_value(state, 'filter_orientation').classes('w-full')
                        ui.button('Применить', on_click=tags_gallery_ui.refresh).props('outline color=pink-800').classes('h-[40px]')

                with ui.row().classes('w-full justify-center my-0 items-center gap-4'):
                    ui.button(icon='chevron_left', on_click=lambda: change_page(-1)).props('flat outline color=white')
                    ui.label(f'Страница {state.tags_page} из {total_pages}').classes('text-gray-300 font-bold')
                    ui.button(icon='chevron_right', on_click=lambda: change_page(1)).props('flat outline color=white')

            scroll_id = 'tags_scroll_area'
            with ui.column().classes('w-full flex-1 overflow-y-auto p-4 relative').props(f'id="{scroll_id}"'):
                start_idx = (state.tags_page - 1) * ITEMS_PER_PAGE
                page_items = filtered_results[start_idx : start_idx + ITEMS_PER_PAGE]
                all_paths = [p for s, p, t in filtered_results]
                _path_idx = {p: i for i, p in enumerate(all_paths)}

                if not page_items:
                    ui.label("Нет файлов, подходящих под выбранный фильтр.").classes("text-gray-400 m-4")

                with ui.grid(columns=int(state.grid_columns)).classes('w-full gap-6 pb-10'):
                    for score, path, tags_dict in page_items:
                        safe_path = urllib.parse.quote(path)
                        global_index = _path_idx[path]
                        
                        # Берем топ-3 тегов для предпросмотра
                        top_tags = sorted(tags_dict.items(), key=lambda x: x[1], reverse=True)[:3]
                        top_tags_str = ", ".join([f"{k}" for k, v in top_tags])
                        
                        with ui.card().classes('bg-gray-800 border border-gray-700 hover:border-pink-500 transition-colors p-0 overflow-hidden relative'):
                            with ui.row().classes('absolute top-2 left-2 bg-black/60 rounded px-1 z-10'):
                                ui.checkbox().bind_value(state.sel_tags, path).on('click', lambda e, i=global_index, p=path: _dupes_shift_click(e, i, p, 'tags'), ['shiftKey'])

                            if path.lower().endswith(SUPPORTED_VIDEOS):
                                ui.label('▶ ВИДЕО').classes('absolute top-2 right-2 bg-blue-600/90 text-white text-[10px] font-bold px-1.5 py-0.5 rounded z-10 pointer-events-none shadow')

                            with ui.context_menu():
                                ui.menu_item('Скопировать путь', on_click=lambda p=path: ui.clipboard.write(p))
                                ui.menu_item('Копировать картинку', on_click=lambda p=path: copy_image_to_clipboard(p))
                                ui.menu_item('Открыть папку', on_click=lambda p=path: reveal_file_native(p))
                                ui.separator()
                                ui.menu_item('Удалить файл (В корзину)', on_click=lambda p=path: _spawn(delete_items([p], 'tags'))).classes('text-red-400')

                            ui.image(f"/thumb/{safe_path}").classes('w-full aspect-square object-contain cursor-pointer bg-black').props('fit=contain loading="lazy"').on('click', lambda e, idx=global_index: open_media(idx, all_paths))
                            
                            with ui.row().classes('w-full justify-between items-center p-2 bg-gray-800'):
                                ui.label(top_tags_str).classes('text-pink-400 font-bold text-xs truncate max-w-[80%]').tooltip(", ".join([f"{k} ({v:.2f})" for k, v in top_tags]))
                                ui.button(icon='sell', on_click=lambda p=path, d=tags_dict: show_tags_debug(p, d)).props('flat round dense color=white').tooltip('Все теги')
                            ui.label(os.path.basename(path)).classes('text-xs text-gray-400 px-2 pb-2 truncate w-full').tooltip(path)
                        
            ui.button(icon='keyboard_arrow_up', on_click=lambda: _fire_js(f'document.getElementById("{scroll_id}").scrollTo({{top: 0, behavior: "smooth"}})')).props('round color=pink-800').classes('absolute bottom-6 right-6 z-50 shadow-lg').tooltip('Наверх')

    async def auto_select_worst_dupes():
        ui.notify("Анализ всех файлов (в т.ч. скрытых)...", type="info")
        
        def task():
            c = search_engine.db_cache.conn.cursor()
            # Batched lookup of only the paths present in dupes results
            # (previously a full-table SELECT loaded metadata for every indexed file)
            info = {}
            _auto_paths = [p for g in state.dupes_results for p in g["paths"]]
            for _i in range(0, len(_auto_paths), 900):
                _chunk = _auto_paths[_i:_i+900]
                _ph = ','.join(['?']*len(_chunk))
                c.execute(f"SELECT path, size_mb, width, height FROM files WHERE path IN ({_ph})", _chunk)
                for _row in c.fetchall():
                    info[_row[0]] = _row[1:]
            
            updates = {}
            for group in state.dupes_results:
                scored =[]
                for p in group["paths"]:
                    size, w, h = info.get(p, (0, 0, 0))
                    res = (w or 0) * (h or 0)
                    scored.append((res, size or 0, p))
                
                # Сортируем: сначала самое большое разрешение, потом самый большой вес
                scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
                updates[scored[0][2]] = False # Лучший файл - оставляем (снимаем галочку)
                for item in scored[1:]:
                    updates[item[2]] = True   # Все остальные (в т.ч. скрытые) - помечаем на удаление
            return updates
            
        updates = await run.io_bound(task)
        state.sel_dupes.update(updates)
        if not dupes_soft_render(range(len(state.dupes_page_groups))):
            await _await_refreshable(_refresh_dupes_gallery())
        ui.notify("Худшие дубликаты (включая скрытые) помечены на удаление!", type="positive", color="green")

    @ui.refreshable
    async def dupes_gallery_ui():
        global _dupes_gallery_ref
        _dupes_gallery_ref = dupes_gallery_ui  # page-local -> module-level (harness)
        if not state.dupes_results:
            ui.label("Найденные дубликаты появятся здесь...").classes("text-gray-400 m-4")
            return
        
        await asyncio.sleep(0.001)

        # --- ПРИМЕНЕНИЕ ФИЗ. ФИЛЬТРОВ ---
        all_paths_in_dupes = [p for g in state.dupes_results for p in g["paths"]]
        valid_paths = await get_physically_valid_paths_async(all_paths_in_dupes)
        
        filtered_dupes =[]
        for g in state.dupes_results:
            new_g = [p for p in g["paths"] if p in valid_paths]
            if len(new_g) > 0:
                filtered_dupes.append({"ref": g, "name": g["name"], "paths": new_g})
            
        # ЖЕСТКИЕ ЛИМИТЫ ДЛЯ АБСОЛЮТНОЙ СТАБИЛЬНОСТИ
        GROUPS_PER_PAGE = int(state.groups_per_page)
        MAX_ITEMS_PER_GROUP = 40
        # Адаптивный лимит свернутой ленты (см. вкладку кластеров): без него
        # 20 групп x 40 карточек рвут websocket
        COLLAPSED_CAP = MAX_ITEMS_PER_GROUP if GROUPS_PER_PAGE <= 8 else (20 if GROUPS_PER_PAGE <= 14 else 12)  
        
        total_pages = max(1, (len(filtered_dupes) + GROUPS_PER_PAGE - 1) // GROUPS_PER_PAGE)
        if getattr(state, 'dupes_page', 1) > total_pages: state.dupes_page = 1
        
        async def change_page(d):
            state.dupes_page = max(1, min(total_pages, getattr(state, 'dupes_page', 1) + d))
            await _await_refreshable(_refresh_dupes_gallery())

        def _bump_phys_memo_if():
            # Only invalidate the physical-filter memo when one actually exists
            # (attribute is created lazily by get_physically_valid_paths_async).
            if getattr(state, '_phys_filter_memo', None) is not None:
                _bump_phys_memo()

        with ui.column().classes('w-full h-full flex flex-col p-0 m-0 gap-0 relative'):
            with ui.column().classes('w-full shrink-0 bg-gray-900 p-4 pb-2 border-b border-gray-800 z-20 gap-0 shadow-md'):
                with ui.row().classes('w-full flex justify-between items-center p-2 bg-gray-800 rounded-lg mb-2'):
                    with ui.row().classes('gap-2 items-center'):
                        ui.button('АВТО-ВЫБОР ХУДШИХ', icon='auto_awesome', on_click=auto_select_worst_dupes).props('color=orange text-black font-bold dense')
                        ui.button('Выбрать всё', on_click=lambda: ui.timer(0, lambda: set_all('dupes', True), once=True)).props('outline color=white dense')
                        ui.button('Снять всё', on_click=lambda: ui.timer(0, lambda: set_all('dupes', False), once=True)).props('outline color=white dense')
                        ui.button(icon='filter_alt', on_click=lambda: (setattr(state, 'show_phys_filters_dupes', not getattr(state, 'show_phys_filters_dupes', False)), _refresh_dupes_gallery_sync())).props('flat color=gray dense').tooltip('Доп. фильтры')
                    with ui.row().classes('gap-2 items-center'):
                        ui.button('Копировать по группам ✔', icon='content_copy', on_click=lambda: _spawn(execute_dupes_action('copy'))).props('color=orange-800 text-white font-bold dense')
                        ui.button('Переместить по группам ✔', icon='drive_file_move', on_click=lambda: _spawn(execute_dupes_action('move'))).props('color=orange-600 text-white font-bold dense')
                        ui.button('УДАЛИТЬ ВЫДЕЛЕННЫЕ ✔', icon='delete_forever', on_click=lambda: _spawn(delete_items([p for p, c in state.sel_dupes.items() if c], 'dupes'))).props('color=red-10 text-white dense')

                if getattr(state, 'show_phys_filters_dupes', False):
                    with ui.row().classes('w-full bg-gray-800/50 p-2 rounded-lg mb-2 items-end gap-4 border border-gray-700'):
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Разрешение (Max сторона, px):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.0f').bind_value(state, 'filter_min_res').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.0f').bind_value(state, 'filter_max_res').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Вес (МБ):').classes('text-xs text-gray-400')
                            with ui.row().classes('w-full gap-2 flex-nowrap'):
                                ui.number('Мин', value=0, format='%.1f').bind_value(state, 'filter_min_size').classes('flex-1')
                                ui.number('Макс', value=10000, format='%.1f').bind_value(state, 'filter_max_size').classes('flex-1')
                        with ui.column().classes('gap-1 flex-1'):
                            ui.label('Ориентация:').classes('text-xs text-gray-400')
                            ui.select(['Любая', 'Горизонтальная', 'Вертикальная', 'Квадрат'], value='Любая').bind_value(state, 'filter_orientation').classes('w-full')
                        # Filter params changed: drop the memo so fresh values take effect
                        ui.button('Применить', on_click=lambda: (_bump_phys_memo(), _refresh_dupes_gallery_sync())).props('outline color=orange-800').classes('h-[40px]')

                with ui.row().classes('w-full justify-center my-0 items-center gap-4'):
                    ui.button(icon='chevron_left', on_click=lambda: (_bump_phys_memo_if(), _spawn(change_page(-1)))).props('flat outline color=white')
                    ui.label(f'Страница {getattr(state, "dupes_page", 1)} из {total_pages}').classes('text-gray-300 font-bold')
                    ui.button(icon='chevron_right', on_click=lambda: (_bump_phys_memo_if(), _spawn(change_page(1)))).props('flat outline color=white')

            scroll_id = 'dupes_scroll_area'
            with ui.column().classes('w-full flex-1 overflow-y-auto p-4 relative').props(f'id="{scroll_id}"'):
                start_idx = (getattr(state, 'dupes_page', 1) - 1) * GROUPS_PER_PAGE
                page_groups = filtered_dupes[start_idx : start_idx + GROUPS_PER_PAGE]
                
                if not page_groups:
                    ui.label("Нет файлов, подходящих под выбранный фильтр.").classes("text-gray-400 m-4")

                # Fast strips must never outlive their DOM: cleared on every render
                state.dupes_strips = {}

                # state.dupes_page_groups: пути групп ТЕКУЩЕЙ страницы (НЕ всех
                # результатов!). gid в событиях лент — индекс внутри страницы,
                # общие действия должны адресовать именно видимые группы.
                state.dupes_page_groups = [g["paths"] for g in page_groups]

                ITEMS_PER_INNER_PAGE = 60 # Лимит при развороте (старый рендерер)

                # ОДИН пакетный запрос метаданных на страницу вместо SELECT на каждую
                # карточку (раньше до 800 отдельных запросов SQLite за один рендер)
                _info_map = {}
                try:
                    _page_paths = [p for _g in page_groups for p in _g["paths"]]
                    _c_info = search_engine.db_cache.conn.cursor()
                    for _i in range(0, len(_page_paths), 900):
                        _chunk = _page_paths[_i:_i+900]
                        _ph = ','.join(['?']*len(_chunk))
                        _c_info.execute(f"SELECT path, size_mb, width, height FROM files WHERE path IN ({_ph})", _chunk)
                        for _row in _c_info.fetchall():
                            _info_map[_row[0]] = _row[1:]
                except Exception:
                    pass

                async def render_dupe_group(group_idx, group_obj):
                    group = group_obj["paths"]

                    if state.fast_group_cards:
                        # === БЫСТРЫЙ РЕНДЕР: шапка группы — нативные NiceGUI-
                        # элементы, лента — один HTML-блок. По умолчанию
                        # РАЗВЕРНУТА; кнопка «Свернуть» в шапке складывает
                        # группу в ОДНУ строку (горизонтальная прокрутка) +
                        # чип «ещё N». Постраничности внутри групп нет:
                        # развёрнутая лента показывает ВСЕ карточки группы.
                        fast_render_group_card('dupes', group_idx, group_obj, _info_map,
                                               collapsed_cap=FAST_DUPES_COLLAPSED,
                                               start_expanded=True)
                        return  # быстрый рендер группы завершён
                    is_expanded = {'val': False}
                    inner_page = {'val': 1}
                    
                    with ui.card().classes('w-full bg-gray-800 border border-gray-700 p-2 mb-4'):
                        with ui.row().classes('w-full justify-between items-center px-2 mb-2 flex-nowrap'):
                            with ui.row().classes('gap-2 items-center flex-1 min-w-0'):
                                ui.icon('folder_copy', color='orange-400', size='sm')
                                ui.input(value=group_obj["name"], on_change=lambda e: group_obj["ref"].update({"name": e.value})).classes('flex-1').props('dense borderless input-class="text-orange-400 font-bold text-lg"')
                                ui.label(f"(Файлов: {len(group)})").classes('font-bold text-orange-400 whitespace-nowrap')
                            
                            with ui.row().classes('gap-2 items-center shrink-0'):
                                async def select_group(val):
                                    for p in group: state.sel_dupes[p] = val
                                    await update_view()
                                async def invert_group():
                                    for p in group: state.sel_dupes[p] = not state.sel_dupes.get(p, False)
                                    await update_view()
                                    
                                ui.button('Выделить', on_click=lambda: asyncio.create_task(select_group(True))).props('outline size=sm color=green')
                                ui.button('Снять', on_click=lambda: asyncio.create_task(select_group(False))).props('outline size=sm color=red')
                                ui.button('Инверт.', on_click=lambda: asyncio.create_task(invert_group())).props('outline size=sm color=blue').tooltip('Инвертировать выделение')
                                
                                btn_toggle = ui.button('Развернуть', on_click=lambda: asyncio.create_task(toggle_expand())).props('size=sm color=gray')
                                if len(group) <= COLLAPSED_CAP:
                                    btn_toggle.set_visibility(False)

                        content_container = ui.column().classes('w-full p-0 m-0')

                        async def toggle_expand():
                            is_expanded['val'] = not is_expanded['val']
                            inner_page['val'] = 1
                            btn_toggle.text = 'Свернуть' if is_expanded['val'] else 'Развернуть'
                            btn_toggle._props['color'] = 'orange' if is_expanded['val'] else 'gray'
                            btn_toggle.update()
                            await update_view()

                        async def update_view():
                            content_container.clear()
                            with content_container:
                                start_i = 0
                                if is_expanded['val']:
                                    start_i = (inner_page['val'] - 1) * ITEMS_PER_INNER_PAGE
                                    end_i = start_i + ITEMS_PER_INNER_PAGE
                                    visible_group = group[start_i:end_i]
                                    row_cls = 'w-full gap-4 pb-2 items-start flex-wrap'
                                else:
                                    visible_group = group[:COLLAPSED_CAP]
                                    row_cls = 'w-full gap-4 pb-2 items-start overflow-x-auto flex-nowrap'

                                hidden_count = 0 if is_expanded['val'] else len(group) - COLLAPSED_CAP

                                with ui.row().classes(row_cls):
                                    for _vi, path in enumerate(visible_group):
                                        safe_path = urllib.parse.quote(path)
                                        local_index = start_i + _vi
                                        
                                        with ui.column().classes('w-[200px] shrink-0 relative bg-gray-900 rounded overflow-hidden border border-gray-700 hover:border-orange-500 transition-colors'):
                                            with ui.row().classes('absolute top-2 left-2 bg-black/60 rounded px-1 z-10'):
                                                ui.checkbox().bind_value(state.sel_dupes, path).on('click', lambda e, i=local_index, p=path, paths=group: _dupes_shift_click(e, i, p, 'dupes', paths),['shiftKey'])
                                            
                                            if path.lower().endswith(SUPPORTED_VIDEOS):
                                                ui.label('▶ ВИДЕО').classes('absolute top-2 right-2 bg-blue-600/90 text-white text-[10px] font-bold px-1.5 py-0.5 rounded z-10 pointer-events-none shadow')

                                            # Shared context menu (see dupe_ctx_menu in index_page):
                                            # one QMenu for the whole tab; the anchor forwards the
                                            # right-click coordinates so the menu opens at the cursor
                                            ui.label().style('display:none').on(
                                                'contextmenu',
                                                lambda e, p=path: (
                                                    setattr(state, 'dupe_ctx_path', p),
                                                    state.dupe_ctx_open(e.args if isinstance(e.args, dict) else {}),
                                                ) if getattr(state, 'dupe_ctx_open', None) else None,
                                                ['clientX', 'clientY'],
                                            )

                                            # Плеер ограничен текущей группой
                                            ui.image(f"/thumb/{safe_path}").classes('w-full h-[150px] object-contain cursor-pointer bg-black').props('fit=contain loading="lazy"').on('click', lambda e, idx=local_index, paths=group: open_media(idx, paths))
                                            
                                            info = _info_map.get(path)
                                            size_str = f"{info[0]:.2f} MB" if info and info[0] else "N/A"
                                            res_str = f"{info[1]}x{info[2]}" if info and info[1] else "N/A"
                                            
                                            with ui.column().classes('p-2 gap-0 w-full'):
                                                with ui.row().classes('w-full justify-between items-center'):
                                                    ui.label(res_str).classes('text-green-400 font-bold text-xs')
                                                    ui.button(icon='folder', on_click=lambda p=path: reveal_file_native(p)).props('flat round dense color=white size=xs').tooltip('Открыть папку')
                                                ui.label(size_str).classes('text-yellow-400 font-bold text-xs')
                                                # Native title attribute instead of a per-card QTooltip component
                                                ui.label(os.path.basename(path)).classes('text-gray-400 text-[10px] truncate w-full').props(f'title={json.dumps(path)}')

                                        if (_vi + 1) % 8 == 0:
                                            await asyncio.sleep(0)

                                    if hidden_count > 0 and not is_expanded['val']:
                                        with ui.card().classes('w-[200px] h-[210px] shrink-0 flex flex-col items-center justify-center bg-gray-900 border border-dashed border-gray-600 gap-2 p-4 cursor-pointer hover:border-orange-500 transition-colors').on('click', toggle_expand):
                                            ui.icon('more_horiz', size='3rem').classes('text-gray-500')
                                            ui.label(f"+ еще {hidden_count} шт.").classes('text-center font-bold text-gray-300 text-lg')
                                            ui.label("Нажмите, чтобы развернуть").classes('text-[10px] text-center text-orange-400')
                                            
                                # Внутренняя пагинация для больших групп
                                if is_expanded['val'] and len(group) > ITEMS_PER_INNER_PAGE:
                                    tot_inner_pages = max(1, (len(group) + ITEMS_PER_INNER_PAGE - 1) // ITEMS_PER_INNER_PAGE)
                                    
                                    async def change_inner_page(d):
                                        inner_page['val'] = max(1, min(tot_inner_pages, inner_page['val'] + d))
                                        await update_view()

                                    with ui.row().classes('w-full justify-center items-center gap-4 py-2 border-t border-gray-700 mt-2'):
                                        ui.button(icon='chevron_left', on_click=lambda: (_bump_phys_memo_if(), _spawn(change_inner_page(-1)))).props('flat outline color=orange size=sm')
                                        ui.label(f'Под-страница {inner_page["val"]} из {tot_inner_pages}').classes('text-gray-400 text-xs font-bold')
                                        ui.button(icon='chevron_right', on_click=lambda: (_bump_phys_memo_if(), _spawn(change_inner_page(1)))).props('flat outline color=orange size=sm')

                        await update_view() # Первичная отрисовка при создании

                for group_idx, group in enumerate(page_groups):
                    await render_dupe_group(group_idx, group)
                    # Без паузы event-loop блокируется и websocket отстегивается
                    await asyncio.sleep(0)

                # Синхронизация с DOM: карточки отрисованы с актуальным выделением
                state.dupes_rendered_sel = {p: bool(state.sel_dupes.get(p, False))
                                            for g in state.dupes_page_groups for p in g}

            ui.button(icon='keyboard_arrow_up', on_click=lambda: _fire_js(f'document.getElementById("{scroll_id}").scrollTo({{top: 0, behavior: "smooth"}})')).props('round color=orange-800').classes('absolute bottom-6 right-6 z-50 shadow-lg').tooltip('Наверх')

    # --- ОСНОВНАЯ РАБОЧАЯ ОБЛАСТЬ ---
    with ui.tab_panels(tabs).bind_value(state, 'current_tab').classes('w-full bg-[#121212] p-0'):
        
        # ВКЛАДКА 1: ПОИСК
        with ui.tab_panel(tab_search).classes('w-full h-[calc(100vh-115px)] p-4 flex flex-row flex-nowrap items-stretch gap-4'):
            with ui.column().classes('w-[350px] shrink-0 bg-gray-900 rounded-xl border border-gray-800 shadow-lg flex flex-col overflow-hidden p-0 gap-0'):
                with ui.row().classes('w-full p-4 pb-2 shrink-0 border-b border-gray-800 bg-gray-900 z-10'):
                    ui.label('Параметры поиска').classes('text-lg font-bold')
                
                with ui.column().classes('w-full flex-1 overflow-y-auto p-4 gap-2 min-h-0'):
                    with ui.row().classes('w-full items-start gap-1 flex-nowrap'):
                        inp_dir = ui.textarea('Папки (каждая с новой строки)', value=cfg.get('inp_dir', '')).classes('flex-grow').props('rows=2')
                        with ui.column().classes('gap-0 pt-2'):
                            ui.button(icon='create_new_folder', on_click=lambda: _spawn(select_folder_multi(inp_dir))).props('flat round dense').tooltip('Добавить папку')
                            ui.button(icon='delete_sweep', on_click=lambda: clear_folder_cache_multi(inp_dir.value)).props('flat round dense text-color=red').tooltip('Очистить кэш этих папок')
                    
                    inp_query = ui.input('Запрос или путь', value=cfg.get('inp_query', '')).classes('w-full')
                    
                    with ui.row().classes('w-full gap-2'):
                        chk_img = ui.checkbox('Картинки', value=cfg.get('chk_img', True))
                        chk_vid = ui.checkbox('Видео', value=cfg.get('chk_vid', True))
                        chk_txt = ui.checkbox('Текст', value=cfg.get('chk_txt', False))
                    
                    emb_model = ui.select(ALL_EMBEDDING_MODELS, value=cfg.get('emb_model', 'Qwen/Qwen3-VL-Embedding-2B'), label='Модель').classes('w-full').tooltip('Hyphonical/Qwen3-VL-Embedding-2B-NSFW - LoRA-адаптер NSFW, накладывается на базу Qwen3-VL-Embedding-2B')
                    top_k = ui.number('Топ K', value=cfg.get('top_k', 50), format='%.0f').classes('w-full')
                    use_reranker = ui.switch('Глубокий анализ (Reranker)', value=cfg.get('use_reranker', False))
                    rerank_model = ui.select(['Qwen/Qwen3-VL-Reranker-2B', 'Qwen/Qwen3-VL-Reranker-8B'], value=cfg.get('rerank_model', 'Qwen/Qwen3-VL-Reranker-2B')).classes('w-full').bind_visibility_from(use_reranker, 'value')
                    
                    chk_prefix_search = ui.checkbox('Писать Score в имя при копировании', value=cfg.get('chk_prefix_search', False)).classes('text-sm text-gray-300 w-full mt-2')

                    with ui.expansion('Тонкие настройки поиска', icon='tune').classes('w-full bg-gray-800/50 rounded-lg border border-gray-700 mt-2'):
                        with ui.row().classes('w-full gap-2 px-2 pt-2'):
                            batch_size = ui.number('Батч', value=cfg.get('batch_size', 16), format='%.0f').classes('w-[45%]')
                            video_frames = ui.number('Кадры', value=cfg.get('video_frames', 4), format='%.0f').classes('w-[45%]')
                        with ui.row().classes('w-full gap-2 px-2'):
                            emb_size = ui.number('Рез. (Ф1)', value=cfg.get('emb_size', 512), format='%.0f').classes('w-[45%]')
                            rerank_size = ui.number('Рез. (Ф2)', value=cfg.get('rerank_size', 800), format='%.0f').classes('w-[45%]')
                        with ui.row().classes('w-full gap-2 px-2 pb-2'):
                            search_quant_mode = ui.select(['None', '8-bit', '4-bit'], value=cfg.get('search_quant_mode', 'None'), label='Квант').classes('w-[45%]')
                            min_score = ui.number('Мин Score', value=cfg.get('min_score', 0.25), format='%.2f', step=0.05).classes('w-[45%]')
                        sage_cb = ui.checkbox('SageAttention (быстрее, немного меняет эмбеддинги)', value=cfg.get('sage_attention', False)) \
                            .props('dense').classes('text-xs text-gray-400 px-2 pb-2')
                        async def _toggle_sage(e):
                            save_config({'sage_attention': e.value})
                            if e.value: apply_sage_attention()
                            else: restore_sdpa()
                        sage_cb.on_value_change(_toggle_sage)
                        
                        with ui.column().classes('w-full gap-0 px-2 pb-2 pt-2 border-t border-gray-700'):
                            search_nsfw_filter = ui.toggle(['Все', 'Только SFW', 'Только NSFW'], value=cfg.get('search_nsfw_filter', 'Все')).classes('w-full text-xs mb-1')
                            search_strict_nsfw = ui.checkbox('Строгий режим (скрывать файлы, которых нет в базе NSFW)', value=cfg.get('search_strict_nsfw', False)) \
                                .classes('text-xs text-red-400') \
                                .bind_visibility_from(search_nsfw_filter, 'value', value=lambda v: v != 'Все')

                async def run_search_action():
                    save_config({
                        'inp_dir': inp_dir.value, 'inp_query': inp_query.value,
                        'chk_img': chk_img.value, 'chk_vid': chk_vid.value, 'chk_txt': chk_txt.value,
                        'emb_model': emb_model.value, 'top_k': top_k.value,
                        'use_reranker': use_reranker.value, 'rerank_model': rerank_model.value,
                        'batch_size': batch_size.value, 'video_frames': video_frames.value,
                        'emb_size': emb_size.value, 'rerank_size': rerank_size.value,
                        'search_quant_mode': search_quant_mode.value, 'min_score': min_score.value,
                        'chk_prefix_search': chk_prefix_search.value,
                        'search_nsfw_filter': search_nsfw_filter.value, 'search_strict_nsfw': search_strict_nsfw.value
                    })
                    if not inp_dir.value or not inp_query.value: return ui.notify("Укажите папку и запрос!", type='warning')
                    
                    state.is_processing = True
                    search_engine.cancel_flag = False
                    state.search_results.clear()
                    state.sel_search.clear()
                    state.search_page = 1
                    search_gallery_ui.refresh()
                    btn_search.disable()
                    aesthetic_engine.unload()
                    nsfw_engine.unload()
                    face_engine.unload()
                    tag_engine.unload()
                    
                    exts =[]
                    if chk_img.value: exts.extend(SUPPORTED_IMAGES)
                    if chk_vid.value: exts.extend(SUPPORTED_VIDEOS)
                    if chk_txt.value: exts.extend(SUPPORTED_TEXTS)
                    
                    def task():
                        try:
                            state.add_log(f"Запуск умного поиска по запросу: '{inp_query.value}'")
                            search_engine.video_frames = int(video_frames.value)
                            search_engine.emb_size = int(emb_size.value)
                            search_engine.rerank_size = int(rerank_size.value)
                            search_engine.quant_mode = search_quant_mode.value
                            
                            state.search_base_dir = inp_dir.value
                            q_emb, q_rank = search_engine.prepare_query(inp_query.value)
                            cands = search_engine.phase1_recall(inp_dir.value, inp_query.value, q_emb, int(top_k.value), emb_model.value, int(batch_size.value), tuple(exts))
                            
                            if use_reranker.value: 
                                cands = search_engine.phase2_rerank(inp_query.value, q_rank, cands, float(min_score.value), rerank_model.value)

                            if search_nsfw_filter.value != 'Все':
                                danger_map = search_engine.db_cache.get_max_danger_scores([path for _, path in cands])
                                filtered_cands =[]
                                for score, path in cands:
                                    danger = danger_map.get(path, -1.0)
                                    if danger == -1.0:
                                        if search_strict_nsfw.value: continue
                                        else:
                                            if search_nsfw_filter.value == 'Только NSFW': continue 
                                    else:
                                        is_nsfw = danger >= state.nsfw_threshold
                                        if search_nsfw_filter.value == 'Только SFW' and is_nsfw: continue
                                        if search_nsfw_filter.value == 'Только NSFW' and not is_nsfw: continue
                                    filtered_cands.append((score, path))
                                cands = filtered_cands
                                
                            state.search_results = cands
                            state.sel_search = {path: False for _, path in cands}
                            state.add_log("✅ Поиск успешно завершен!")
                        except Exception as e: state.add_log(f"❌ Ошибка поиска: {e}")
                        finally:
                            state.status_text = "Применение фильтров и рендеринг..."
                            state.progress = 1.0
                            state.is_processing = False

                    await run.io_bound(task)
                    search_gallery_ui.refresh()
                    btn_search.enable()
                    state.status_text = "Готово!"

                with ui.row().classes('w-full p-4 pt-2 shrink-0 border-t border-gray-800 bg-gray-900 z-10'):
                    btn_search = ui.button('🚀 Искать', on_click=run_search_action).classes('w-full bg-blue-600 hover:bg-blue-500 font-bold')

            with ui.column().classes('flex-1 w-0 bg-gray-900 rounded-xl border border-gray-800 overflow-hidden h-full relative p-0'):
                await search_gallery_ui()

        # ВКЛАДКА 2: ЭСТЕТИКА
        with ui.tab_panel(tab_aesthetic).classes('w-full h-[calc(100vh-115px)] p-4 flex flex-row flex-nowrap items-stretch gap-4'):
            with ui.column().classes('w-[350px] shrink-0 bg-gray-900 rounded-xl border border-gray-800 shadow-lg flex flex-col overflow-hidden p-0 gap-0'):
                with ui.row().classes('w-full p-4 pb-2 shrink-0 border-b border-gray-800 bg-gray-900 z-10'):
                    ui.label('Оценка Эстетики').classes('text-lg font-bold')
                
                    with ui.row().classes('w-full items-start gap-1 flex-nowrap'):
                        rate_dir = ui.textarea('Папки (каждая с новой строки)', value=cfg.get('rate_dir', '')).classes('flex-grow').props('rows=2')
                        with ui.column().classes('gap-0 pt-2'):
                            ui.button(icon='create_new_folder', on_click=lambda: _spawn(select_folder_multi(rate_dir))).props('flat round dense').tooltip('Добавить папку')
                            ui.button(icon='delete_sweep', on_click=lambda: clear_folder_cache_multi(rate_dir.value)).props('flat round dense text-color=red').tooltip('Очистить кэш этих папок')

                    with ui.row().classes('w-full gap-2'):
                        chk_img_aes = ui.checkbox('Картинки', value=cfg.get('chk_img_aes', True))
                        chk_vid_aes = ui.checkbox('Видео', value=cfg.get('chk_vid_aes', False))

                    top_n_rate = ui.number('Оставить ТОП (шт)', value=cfg.get('top_n_rate', 100), format='%.0f').classes('w-full')
                    chk_prefix_aes = ui.checkbox('Писать Оценку в имя при копировании', value=cfg.get('chk_prefix_aes', False)).classes('text-sm text-gray-300 w-full mt-2')

                    with ui.expansion('Тонкие настройки', icon='tune').classes('w-full bg-gray-800/50 rounded-lg border border-gray-700 mt-2'):
                        with ui.row().classes('w-full gap-2 px-2 pt-2'):
                            aes_batch_size = ui.number('Батч', value=cfg.get('aes_batch_size', 16), format='%.0f').classes('w-[45%]')
                            aes_video_frames = ui.number('Кадры', value=cfg.get('aes_video_frames', 4), format='%.0f').classes('w-[45%]')
                        with ui.row().classes('w-full gap-2 px-2 pb-2'):
                            aes_max_dim = ui.number('Лимит разр.', value=cfg.get('aes_max_dim', 512), format='%.0f').classes('w-[45%]')
                            aes_quant_mode = ui.select(['None', '8-bit', '4-bit'], value=cfg.get('aes_quant_mode', 'None'), label='Квант').classes('w-[45%]')
                            
                        with ui.column().classes('w-full gap-0 px-2 pb-2 pt-2 border-t border-gray-700'):
                            aes_nsfw_filter = ui.toggle(['Все', 'Только SFW', 'Только NSFW'], value=cfg.get('aes_nsfw_filter', 'Все')).classes('w-full text-xs mb-1')
                            aes_strict_nsfw = ui.checkbox('Строгий режим (скрывать файлы, которых нет в базе NSFW)', value=cfg.get('aes_strict_nsfw', False)) \
                                .classes('text-xs text-red-400') \
                                .bind_visibility_from(aes_nsfw_filter, 'value', value=lambda v: v != 'Все')
                
                async def run_aesthetic_action():
                    save_config({
                        'rate_dir': rate_dir.value, 'chk_img_aes': chk_img_aes.value, 'chk_vid_aes': chk_vid_aes.value,
                        'top_n_rate': top_n_rate.value, 'aes_batch_size': aes_batch_size.value, 
                        'aes_video_frames': aes_video_frames.value, 'aes_max_dim': aes_max_dim.value, 
                        'aes_quant_mode': aes_quant_mode.value, 'chk_prefix_aes': chk_prefix_aes.value,
                        'aes_nsfw_filter': aes_nsfw_filter.value, 'aes_strict_nsfw': aes_strict_nsfw.value
                    })
                    if not rate_dir.value: return ui.notify("Укажите папку!", type='warning')
                    
                    state.is_processing = True
                    search_engine.cancel_flag = False
                    state.aesthetic_results.clear()
                    state.sel_aes.clear()
                    state.aes_page = 1
                    aesthetic_gallery_ui.refresh()
                    btn_rate.disable()
                    search_engine._unload_embedding_model()
                    nsfw_engine.unload()
                    face_engine.unload()
                    tag_engine.unload()
                    
                    exts =[]
                    if chk_img_aes.value: exts.extend(SUPPORTED_IMAGES)
                    if chk_vid_aes.value: exts.extend(SUPPORTED_VIDEOS)

                    def bg_task():
                        try:
                            state.add_log(f"Запуск оценки эстетики для папки: '{rate_dir.value}'")
                            aesthetic_engine.batch_size = int(aes_batch_size.value)
                            aesthetic_engine.video_frames = int(aes_video_frames.value)
                            aesthetic_engine.max_dim = int(aes_max_dim.value)
                            aesthetic_engine.quant_mode = aes_quant_mode.value
                            
                            state.aes_base_dir = rate_dir.value
                            n = int(top_n_rate.value)
                            
                            res = aesthetic_engine.evaluate_media(rate_dir.value, tuple(exts))

                            if aes_nsfw_filter.value != 'Все':
                                danger_map = aesthetic_engine.db_cache.get_max_danger_scores([item[1] for item in res])
                                filtered_res =[]
                                for item in res:
                                    path = item[1] 
                                    danger = danger_map.get(path, -1.0)
                                    if danger == -1.0: 
                                        if aes_strict_nsfw.value: continue
                                        else:
                                            if aes_nsfw_filter.value == 'Только NSFW': continue
                                    else:
                                        is_nsfw = danger >= state.nsfw_threshold
                                        if aes_nsfw_filter.value == 'Только SFW' and is_nsfw: continue
                                        if aes_nsfw_filter.value == 'Только NSFW' and not is_nsfw: continue
                                    filtered_res.append(item)
                                res = filtered_res
                                
                            state.aesthetic_results = res[:n]
                            state.sel_aes = {path: False for _, path, _ in state.aesthetic_results}
                            state.add_log("✅ Оценка эстетики завершена!")
                        except Exception as e: state.add_log(f"❌ Ошибка: {e}")
                        finally:
                            state.status_text = "Применение фильтров и рендеринг..."
                            state.progress = 1.0
                            state.is_processing = False

                    await run.io_bound(bg_task)
                    aesthetic_gallery_ui.refresh()
                    btn_rate.enable()
                    state.status_text = "Готово!"
                    
                with ui.row().classes('w-full p-4 pt-2 shrink-0 border-t border-gray-800 bg-gray-900 z-10'):
                    btn_rate = ui.button('✨ Оценить', on_click=run_aesthetic_action).classes('w-full bg-yellow-600 hover:bg-yellow-500 font-bold text-lg')

            with ui.column().classes('flex-1 w-0 bg-gray-900 rounded-xl border border-gray-800 overflow-hidden h-full relative p-0'):
                await aesthetic_gallery_ui()

        # ВКЛАДКА 3: NSFW
        with ui.tab_panel(tab_nsfw).classes('w-full h-[calc(100vh-115px)] p-4 flex flex-row flex-nowrap items-stretch gap-4'):
            with ui.column().classes('w-[350px] shrink-0 bg-gray-900 rounded-xl border border-gray-800 shadow-lg flex flex-col overflow-hidden p-0 gap-0'):
                with ui.row().classes('w-full p-4 pb-2 shrink-0 border-b border-gray-800 bg-gray-900 z-10'):
                    ui.label('NSFW Детектор').classes('text-lg font-bold')
                
                with ui.column().classes('w-full flex-1 overflow-y-auto p-4 gap-2 min-h-0'):
                    with ui.row().classes('w-full items-start gap-1 flex-nowrap'):
                        nsfw_dir = ui.textarea('Папки (каждая с новой строки)', value=cfg.get('nsfw_dir', '')).classes('flex-grow').props('rows=2')
                        with ui.column().classes('gap-0 pt-2'):
                            ui.button(icon='create_new_folder', on_click=lambda: _spawn(select_folder_multi(nsfw_dir))).props('flat round dense').tooltip('Добавить папку')
                            ui.button(icon='delete_sweep', on_click=lambda: clear_folder_cache_multi(nsfw_dir.value)).props('flat round dense text-color=red').tooltip('Очистить кэш этих папок')

                    with ui.row().classes('w-full gap-2'):
                        chk_img_nsfw = ui.checkbox('Картинки', value=cfg.get('chk_img_nsfw', True))
                        chk_vid_nsfw = ui.checkbox('Видео', value=cfg.get('chk_vid_nsfw', False))
                    
                    nsfw_model_sel = ui.select(['prithivMLmods/siglip2-x256-explicit-content', 'strangerguardhf/nsfw-image-detection'], value=cfg.get('nsfw_model', 'prithivMLmods/siglip2-x256-explicit-content'), label='Модель').classes('w-full text-xs')
                    
                    top_n_nsfw = ui.number('Оставить ТОП (шт)', value=cfg.get('top_n_nsfw', 100), format='%.0f').classes('w-full')
                    chk_prefix_nsfw = ui.checkbox('Писать Датчик Опасности в имя', value=cfg.get('chk_prefix_nsfw', False)).classes('text-sm text-gray-300 w-full mt-2')

                    with ui.expansion('Тонкие настройки', icon='tune').classes('w-full bg-gray-800/50 rounded-lg border border-gray-700 mt-2'):
                        with ui.row().classes('w-full gap-2 px-2 pt-2'):
                            nsfw_batch_size = ui.number('Батч', value=cfg.get('nsfw_batch_size', 16), format='%.0f').classes('w-[45%]')
                            nsfw_video_frames = ui.number('Кадры', value=cfg.get('nsfw_video_frames', 4), format='%.0f').classes('w-[45%]')
                        with ui.row().classes('w-full gap-2 px-2 pb-2'):
                            nsfw_max_dim = ui.number('Лимит разр.', value=cfg.get('nsfw_max_dim', 512), format='%.0f').classes('w-[45%]')
                            nsfw_quant_mode = ui.select(['None', '8-bit', '4-bit'], value=cfg.get('nsfw_quant_mode', 'None'), label='Квант').classes('w-[45%]')
                
                async def run_nsfw_action():
                    save_config({
                        'nsfw_dir': nsfw_dir.value, 'chk_img_nsfw': chk_img_nsfw.value, 'chk_vid_nsfw': chk_vid_nsfw.value,
                        'nsfw_model': nsfw_model_sel.value, 'top_n_nsfw': top_n_nsfw.value, 
                        'nsfw_batch_size': nsfw_batch_size.value, 'nsfw_video_frames': nsfw_video_frames.value, 
                        'nsfw_max_dim': nsfw_max_dim.value, 'nsfw_quant_mode': nsfw_quant_mode.value,
                        'chk_prefix_nsfw': chk_prefix_nsfw.value
                    })
                    if not nsfw_dir.value: return ui.notify("Укажите папку!", type='warning')
                    
                    state.is_processing = True
                    search_engine.cancel_flag = False
                    state.nsfw_results.clear()
                    state.sel_nsfw.clear()
                    state.nsfw_page = 1
                    nsfw_gallery_ui.refresh()
                    btn_nsfw.disable()
                    search_engine._unload_embedding_model()
                    aesthetic_engine.unload()
                    face_engine.unload()
                    tag_engine.unload()
                    
                    exts =[]
                    if chk_img_nsfw.value: exts.extend(SUPPORTED_IMAGES)
                    if chk_vid_nsfw.value: exts.extend(SUPPORTED_VIDEOS)

                    def bg_task():
                        try:
                            state.add_log(f"Запуск NSFW сканирования для папки: '{nsfw_dir.value}'")
                            nsfw_engine.batch_size = int(nsfw_batch_size.value)
                            nsfw_engine.video_frames = int(nsfw_video_frames.value)
                            nsfw_engine.max_dim = int(nsfw_max_dim.value)
                            nsfw_engine.quant_mode = nsfw_quant_mode.value
                            
                            state.nsfw_base_dir = nsfw_dir.value
                            n = int(top_n_nsfw.value)
                            
                            res = nsfw_engine.evaluate_media(nsfw_dir.value, nsfw_model_sel.value, tuple(exts))
                                
                            state.nsfw_results = res[:n]
                            state.sel_nsfw = {path: False for _, path, _, _ in state.nsfw_results}
                            state.add_log("✅ NSFW сканирование завершено!")
                        except Exception as e: state.add_log(f"❌ Ошибка: {e}")
                        finally:
                            state.status_text = "Применение фильтров и рендеринг..."
                            state.progress = 1.0
                            state.is_processing = False

                    await run.io_bound(bg_task)
                    nsfw_gallery_ui.refresh()
                    btn_nsfw.enable()
                    state.status_text = "Готово!"
                    
                with ui.row().classes('w-full p-4 pt-2 shrink-0 border-t border-gray-800 bg-gray-900 z-10'):
                    btn_nsfw = ui.button('🚨 Анализ', on_click=run_nsfw_action).classes('w-full bg-red-800 hover:bg-red-700 font-bold text-lg')

            with ui.column().classes('flex-1 w-0 bg-gray-900 rounded-xl border border-gray-800 overflow-hidden h-full relative p-0'):
                await nsfw_gallery_ui()

        # ВКЛАДКА 4: ПОИСК ПО ЛИЦУ (FACE SEARCH)
        with ui.tab_panel(tab_face).classes('w-full h-[calc(100vh-115px)] p-4 flex flex-row flex-nowrap items-stretch gap-4'):
            with ui.column().classes('w-[350px] shrink-0 bg-gray-900 rounded-xl border border-gray-800 shadow-lg flex flex-col overflow-hidden p-0 gap-0'):
                with ui.row().classes('w-full p-4 pb-2 shrink-0 border-b border-gray-800 bg-gray-900 z-10'):
                    ui.label('Поиск по лицу').classes('text-lg font-bold')

                with ui.column().classes('w-full flex-1 overflow-y-auto p-4 gap-2 min-h-0'):
                    with ui.row().classes('w-full items-start gap-1 flex-nowrap'):
                        face_dir = ui.textarea('Папки (каждая с новой строки)', value=cfg.get('face_dir', '')).classes('flex-grow').props('rows=2')
                        with ui.column().classes('gap-0 pt-2'):
                            ui.button(icon='create_new_folder', on_click=lambda: _spawn(select_folder_multi(face_dir))).props('flat round dense').tooltip('Добавить папку')
                            ui.button(icon='delete_sweep', on_click=lambda: clear_folder_cache_multi(face_dir.value)).props('flat round dense text-color=red').tooltip('Очистить кэш этих папок')

                    with ui.row().classes('w-full items-center gap-1 flex-nowrap mt-2'):
                        ref_img = ui.input('Фото с лицом (Референс)', value=cfg.get('ref_img', '')).classes('flex-grow')
                        ui.button(icon='image', on_click=lambda: _spawn(select_file(ref_img))).props('flat round dense')
                        
                    with ui.row().classes('w-full gap-2 mt-2'):
                        chk_img_face = ui.checkbox('Картинки', value=cfg.get('chk_img_face', True))
                        chk_vid_face = ui.checkbox('Видео (1-й кадр)', value=cfg.get('chk_vid_face', False))
                    
                    face_threshold = ui.number('Мин. Сходство (0.0 - 1.0)', value=cfg.get('face_threshold', 0.40), format='%.2f', step=0.05).classes('w-full mt-2')
                    chk_prefix_face = ui.checkbox('Писать Сходство в имя при копировании', value=cfg.get('chk_prefix_face', False)).classes('text-sm text-gray-300 w-full mt-2')

                    with ui.expansion('Тонкие настройки', icon='tune').classes('w-full bg-gray-800/50 rounded-lg border border-gray-700 mt-2'):
                        with ui.row().classes('w-full gap-2 px-2 pt-2 pb-2'):
                            face_batch_size = ui.number('Батч', value=cfg.get('face_batch_size', 16), format='%.0f').classes('w-[45%]')

                async def run_face_action():
                    save_config({
                        'face_dir': face_dir.value, 'ref_img': ref_img.value,
                        'chk_img_face': chk_img_face.value, 'chk_vid_face': chk_vid_face.value,
                        'face_threshold': face_threshold.value, 'chk_prefix_face': chk_prefix_face.value,
                        'face_batch_size': face_batch_size.value
                    })
                    if not face_dir.value or not ref_img.value: return ui.notify("Укажите папку и референсное фото!", type='warning')
                    
                    state.is_processing = True
                    search_engine.cancel_flag = False
                    state.face_results.clear()
                    state.sel_face.clear()
                    state.face_page = 1
                    face_gallery_ui.refresh()
                    btn_face.disable()
                    
                    search_engine._unload_embedding_model()
                    aesthetic_engine.unload()
                    nsfw_engine.unload()
                    tag_engine.unload()
                    
                    exts =[]
                    if chk_img_face.value: exts.extend(SUPPORTED_IMAGES)
                    if chk_vid_face.value: exts.extend(SUPPORTED_VIDEOS)

                    def bg_task():
                        try:
                            state.add_log(f"Запуск поиска лиц для папки: '{face_dir.value}'")
                            face_engine.batch_size = int(face_batch_size.value)
                            state.face_base_dir = face_dir.value
                            
                            res = face_engine.search_faces(ref_img.value, face_dir.value, tuple(exts), float(face_threshold.value))
                                
                            state.face_results = res
                            state.sel_face = {path: False for _, path in state.face_results}
                            state.add_log("✅ Поиск лиц завершен!")
                        except Exception as e: state.add_log(f"❌ Ошибка поиска лиц: {e}")
                        finally:
                            state.status_text = "Применение фильтров и рендеринг..."
                            state.progress = 1.0
                            state.is_processing = False

                    await run.io_bound(bg_task)
                    face_gallery_ui.refresh()
                    btn_face.enable()
                    state.status_text = "Готово!"
                    
                with ui.row().classes('w-full p-4 pt-2 shrink-0 border-t border-gray-800 bg-gray-900 z-10'):
                    btn_face = ui.button('🕵️ Искать Лицо', on_click=run_face_action).classes('w-full bg-teal-600 hover:bg-teal-500 font-bold text-lg')

            with ui.column().classes('flex-1 w-0 bg-gray-900 rounded-xl border border-gray-800 overflow-hidden h-full relative p-0'):
                await face_gallery_ui()

        # ВКЛАДКА: ПЕРСОНАЖИ (уникальные персонажи / датасеты / клипы)
        with ui.tab_panel(tab_chars).classes('w-full h-[calc(100vh-115px)] p-4 flex flex-row flex-nowrap items-stretch gap-4'):
            state.chars_eps = float(cfg.get('chars_eps', state.chars_eps))
            state.chars_min_samples = int(cfg.get('chars_min_samples', state.chars_min_samples))
            state.chars_det_thresh = float(cfg.get('chars_det_thresh', state.chars_det_thresh))
            state.chars_ffmpeg = cfg.get('ffmpeg_path', state.chars_ffmpeg)
            state.chars_video = cfg.get('chars_video', state.chars_video)
            state.chars_project_dir = cfg.get('chars_project_dir', state.chars_project_dir)
            state.chars_interval = float(cfg.get('chars_interval', state.chars_interval))
            state.chars_range_start = str(cfg.get('chars_range_start', '') or '')
            state.chars_range_end = str(cfg.get('chars_range_end', '') or '')
            state.chars_stride = int(cfg.get('chars_stride', state.chars_stride))
            state.chars_clip_min_sec = float(cfg.get('chars_clip_min_sec', state.chars_clip_min_sec))
            state.chars_clip_gap_sec = float(cfg.get('chars_clip_gap_sec', state.chars_clip_gap_sec))
            state.chars_clip_pad_sec = float(cfg.get('chars_clip_pad_sec', state.chars_clip_pad_sec))
            state.chars_clip_max = int(cfg.get('chars_clip_max', state.chars_clip_max))
            state.chars_crop_pad_pct = float(cfg.get('chars_crop_pad_pct', state.chars_crop_pad_pct))
            state.chars_crop_transparent = bool(cfg.get('chars_crop_transparent', state.chars_crop_transparent))
            with ui.column().classes('w-[360px] shrink-0 bg-gray-900 rounded-xl border border-gray-800 shadow-lg flex flex-col overflow-hidden p-0 gap-0'):
                with ui.row().classes('w-full p-4 pb-2 shrink-0 border-b border-gray-800 bg-gray-900 z-10'):
                    ui.label('Датасеты').classes('text-lg font-bold')
                with ui.column().classes('w-full flex-1 overflow-y-auto p-4 gap-2 min-h-0'):
                    ui.label('Проект').classes('text-teal-300 font-bold text-[11px] uppercase tracking-wider')
                    with ui.row().classes('w-full items-start gap-1 flex-nowrap'):
                        chars_video = ui.input('Видео', value=state.chars_video).classes('flex-grow')
                        chars_video.bind_value(state, 'chars_video')
                        chars_video.tooltip('Исходное видео: из него извлекаются кадры и режутся клипы')
                        with ui.column().classes('gap-0 pt-2'):
                            ui.button(icon='movie', on_click=lambda: _spawn(pick_video_file(chars_video))).props('flat round dense').tooltip('Файл видео')
                    with ui.row().classes('w-full items-start gap-1 flex-nowrap mt-2'):
                        chars_project = ui.input('Папка проекта', value=state.chars_project_dir).classes('flex-grow')
                        chars_project.bind_value(state, 'chars_project_dir')
                        chars_project.tooltip('Куда складывать всё: кадры, крапы, датасеты, клипы. Создастся сама')
                        state.chars_project_input = chars_project
                        with ui.column().classes('gap-0 pt-2'):
                            ui.button(icon='create_new_folder', on_click=lambda: _spawn(select_folder(chars_project))).props('flat round dense').tooltip('Папка проекта')
                    with ui.row().classes('w-full items-start gap-1 flex-nowrap mt-2'):
                        chars_ff = ui.input('Путь к ffmpeg', value=state.chars_ffmpeg).classes('flex-grow')
                        chars_ff.bind_value(state, 'chars_ffmpeg')
                        chars_ff.tooltip('Путь к ffmpeg.exe (нужен для кадров и клипов; найду сам, если пусто)')
                        with ui.column().classes('gap-0 pt-2'):
                            ui.button(icon='terminal', on_click=lambda: _spawn(pick_ffmpeg_file(chars_ff))).props('flat round dense').tooltip('ffmpeg.exe')
                    ui.separator().classes('my-2')
                    ui.label('Кадры').classes('text-teal-300 font-bold text-[11px] uppercase tracking-wider')
                    with ui.row().classes('w-full gap-2 mt-1'):
                        chars_interval = ui.number('Интервал кадров, сек', value=state.chars_interval, format='%.2f', step=0.25).classes('flex-1')
                        chars_interval.bind_value(state, 'chars_interval')
                        chars_interval.tooltip('Как часто снимать кадры из видео. 1 = каждый раз, 0.5 = каждый полсекунды, 2 = каждый два')
                    with ui.row().classes('w-full gap-2 mt-1'):
                        chars_rstart = ui.input('Сек с (пусто = с начала)', value=state.chars_range_start).classes('flex-1')
                        chars_rstart.bind_value(state, 'chars_range_start')
                        chars_rstart.tooltip('Обработать только кусок видео: начало в секундах. Пусто = с начала фильма')
                        chars_rend = ui.input('Сек по (пусто = до конца)', value=state.chars_range_end).classes('flex-1')
                        chars_rend.bind_value(state, 'chars_range_end')
                        chars_rend.tooltip('Конец куска в секундах. Пусто = до конца фильма. Для пилота на длинном фильме')
                    ui.separator().classes('my-2')
                    ui.label('Детекция лиц').classes('text-teal-300 font-bold text-[11px] uppercase tracking-wider')
                    ui.label('Кэш всегда включён: лица и эмбеддинги лежат в проекте (faces.json/faces.npz), подкрутка eps — мгновенная').classes('text-gray-500 text-[10px] leading-tight')
                    with ui.row().classes('w-full gap-2 mt-1'):
                        chars_eps = ui.number('eps', value=state.chars_eps, format='%.2f', step=0.05).classes('flex-1')
                        chars_eps.bind_value(state, 'chars_eps')
                        chars_eps.tooltip('Порог склейки лиц в персонажей. Меньше — больше персонажей и возможны дубли, больше — меньше и грубее. 0.6–0.7 для тёмных/кровавых кадров')
                        chars_ms = ui.number('min_samples', value=state.chars_min_samples, format='%.0f').classes('w-[110px]')
                        chars_ms.bind_value(state, 'chars_min_samples')
                        chars_ms.tooltip('Минимум лиц в кластере, чтобы считаться персонажем. Меньше — ловятся редкие, больше — только частые')
                    with ui.row().classes('w-full gap-2 mt-1'):
                        chars_dt = ui.number('det_thresh', value=state.chars_det_thresh, format='%.2f', step=0.05).classes('flex-1')
                        chars_dt.bind_value(state, 'chars_det_thresh')
                        chars_dt.tooltip('Уверенность детекции лиц (0..1). Выше — меньше мусорных лиц, но можно потерять профиль/размытое')
                        chars_stride = ui.number('шаг детекции', value=state.chars_stride, format='%.0f', step=1).classes('w-[130px]')
                        chars_stride.bind_value(state, 'chars_stride')
                        chars_stride.tooltip('Анализировать каждый N-й кадр, остальные подхватывать по соседям. 1 = каждый кадр (медленнее, точнее). На часовике ставь 2–3')
                    ui.separator().classes('my-2')
                    ui.label('Нарезка клипов').classes('text-teal-300 font-bold text-[11px] uppercase tracking-wider')
                    with ui.row().classes('w-full gap-2 mt-1'):
                        chars_cmin = ui.number('мин. длина, сек', value=state.chars_clip_min_sec, format='%.2f').classes('flex-1')
                        chars_cmin.bind_value(state, 'chars_clip_min_sec')
                        chars_cmin.tooltip('Отрезки короче этого не режем — убирается мелкий мусор')
                        chars_cgap = ui.number('склейка пробелов, сек', value=state.chars_clip_gap_sec, format='%.1f').classes('flex-1')
                        chars_cgap.bind_value(state, 'chars_clip_gap_sec')
                        chars_cgap.tooltip('Пропуски между появлениями короче N сек считаются одним отрезком')
                    with ui.row().classes('w-full gap-2 mt-1'):
                        chars_cpad = ui.number('падинг, сек', value=state.chars_clip_pad_sec, format='%.2f').classes('flex-1')
                        chars_cpad.bind_value(state, 'chars_clip_pad_sec')
                        chars_cpad.tooltip('Добавить столько секунд до и после каждого отрезка')
                        chars_cmax = ui.number('макс. клипов', value=state.chars_clip_max, format='%.0f').classes('flex-1')
                        chars_cmax.bind_value(state, 'chars_clip_max')
                        chars_cmax.tooltip('Максимум клипов на персонажа (самые длинные по длительности). 0 = без лимита')
                    ui.separator().classes('my-2')
                    ui.label('✂️ Кроп').classes('text-teal-300 font-bold text-[11px] uppercase tracking-wider')
                    with ui.row().classes('w-full gap-2 mt-1 items-center'):
                        chars_cpad = ui.number('Паддинг, %', value=state.chars_crop_pad_pct, format='%.0f', step=1).classes('flex-1')
                        chars_cpad.bind_value(state, 'chars_crop_pad_pct')
                        chars_cpad.tooltip('Паддинг вокруг маски SAM при нарезке крапа: процент от большей стороны маски (по умолчанию 5%)')
                        chars_ctrans = ui.checkbox('Прозрачный фон', value=state.chars_crop_transparent)
                        chars_ctrans.bind_value(state, 'chars_crop_transparent')
                        chars_ctrans.tooltip('Сохранять PNG в RGBA: маска SAM становится альфа-каналом, фон прозрачный')
                with ui.row().classes('w-full p-4 pt-2 shrink-0 border-t border-gray-800 bg-gray-900 z-10 gap-2 items-center'):
                    ui.button('🎞 Кадры', on_click=lambda: _spawn(run_chars_stage_frames())).classes('flex-1 bg-gray-700 hover:bg-gray-600 font-bold').tooltip('Извлечь/обновить кадры из видео в проекта/frames (интервал и окно выше)')
                    ui.button('🎭 Персонажи', on_click=lambda: _spawn(run_chars_stage_chars())).classes('flex-1 bg-gray-700 hover:bg-gray-600 font-bold').tooltip('Найти уникальных персонажей по лицам — карточки появятся в галерее справа')
            with ui.column().classes('flex-1 w-0 bg-gray-900 rounded-xl border border-gray-800 overflow-hidden h-full relative p-0'):
                characters_gallery_ui()

        # ВКЛАДКА 5: ТЕГИ (DANBOORU)
        with ui.tab_panel(tab_tags).classes('w-full h-[calc(100vh-115px)] p-4 flex flex-row flex-nowrap items-stretch gap-4'):
            with ui.column().classes('w-[350px] shrink-0 bg-gray-900 rounded-xl border border-gray-800 shadow-lg flex flex-col overflow-hidden p-0 gap-0'):
                with ui.row().classes('w-full p-4 pb-2 shrink-0 border-b border-gray-800 bg-gray-900 z-10'):
                    ui.label('Поиск по тегам').classes('text-lg font-bold')
                
                with ui.column().classes('w-full flex-1 overflow-y-auto p-4 gap-2 min-h-0'):
                    with ui.row().classes('w-full items-start gap-1 flex-nowrap'):
                        tags_dir = ui.textarea('Папки (каждая с новой строки)', value=cfg.get('tags_dir', '')).classes('flex-grow').props('rows=2')
                        with ui.column().classes('gap-0 pt-2'):
                            ui.button(icon='create_new_folder', on_click=lambda: _spawn(select_folder_multi(tags_dir))).props('flat round dense').tooltip('Добавить папку')
                            ui.button(icon='delete_sweep', on_click=lambda: clear_folder_cache_multi(tags_dir.value)).props('flat round dense text-color=red').tooltip('Очистить кэш этих папок')

                    with ui.row().classes('w-full gap-2'):
                        chk_img_tags = ui.checkbox('Картинки', value=cfg.get('chk_img_tags', True))
                        chk_vid_tags = ui.checkbox('Видео', value=cfg.get('chk_vid_tags', False))
                    
                    tags_model_sel = ui.select([
                        'Camais03/camie-tagger-v2',
                        'SmilingWolf/wd-vit-tagger-v3',
                        'SmilingWolf/wd-vit-large-tagger-v3',
                        'SmilingWolf/wd-eva02-large-tagger-v3',
                        'SmilingWolf/wd-swinv2-tagger-v3',
                        'SmilingWolf/wd-convnext-tagger-v3',
                        'fancyfeast/joytag'
                    ], value=cfg.get('tags_model', 'Camais03/camie-tagger-v2'), label='Модель').classes('w-full text-xs').tooltip(
                        'camie-v2: максимум качества — 70 527 тегов (персонажи/серии/игры), micro F1 67.3%; ~2× медленнее WD (789 МБ). | '
                        'wd-vit-v3: САМЫЙ БЫСТРЫЙ (379 МБ, F1 0.440). | wd-swinv2/convnext-v3: тот же уровень скорости. | '
                        'wd-vit-large-v3: качество почти EVA02 (F1 0.467), дешевле по VRAM. | wd-eva02-large-v3: лучший из WD (F1 0.477), САМЫЙ МЕДЛЕННЫЙ (1.26 ГБ). | '
                        'joytag: своя линейка тегов (366 МБ). Кэш тегов у каждой модели отдельный — переключаться можно свободно.')
                    
                    # Кнопка подгрузки тегов из БД
                    async def load_available_tags():
                        if not tags_dir.value: return ui.notify("Сначала выберите папку", type='warning')
                        
                        dir_val = tags_dir.value
                        exts =[]
                        if chk_img_tags.value: exts.extend(SUPPORTED_IMAGES)
                        if chk_vid_tags.value: exts.extend(SUPPORTED_VIDEOS)
                        
                        # Берем значение кадров из конфига, так как UI элемент tags_video_frames создается ниже
                        frames_val = int(cfg.get('tags_video_frames', 4))
                        cache_key = f"{tags_model_sel.value}_{frames_val}"
                        
                        ui.notify("🔄 Идет сбор тегов из БД, подождите...", type='info', timeout=2000)
                        
                        def process_tags(directory, extensions, key):
                            all_files = search_engine._gather_files(directory, tuple(extensions))
                            path_to_hash = search_engine.db_cache.get_or_create_hashes(all_files)
                            valid_hashes = set(path_to_hash.values())
                            unique_tags = {}
                            
                            c = search_engine.db_cache.conn.cursor()
                            c.execute("SELECT hash, tags FROM tags_cache WHERE model=?", (key,))
                            db_data = c.fetchall()
                            
                            for row in db_data:
                                h, tags_json = row[0], row[1]
                                if h in valid_hashes and tags_json:
                                    tags = json.loads(tags_json)
                                    for t in tags.keys(): unique_tags[t] = unique_tags.get(t, 0) + 1
                            return unique_tags

                        # Выполняем в фоне, чтобы не заблокировать веб-сервер и не потерять соединение
                        unique_tags = await run.io_bound(process_tags, dir_val, exts, cache_key)
                                
                        if not unique_tags:
                            return ui.notify("В базе нет тегов для этой папки. Нажмите 'Индексировать'.", type='warning')
                            
                        sorted_tags = sorted(unique_tags.keys(), key=lambda x: unique_tags[x], reverse=True)
                        
                        # Ограничиваем до 8000 тегов (этого хватит для 99% базы), а редкие можно вводить вручную
                        top_tags = sorted_tags[:8000]
                        pos_tags_sel.options = top_tags
                        neg_tags_sel.options = top_tags
                        pos_tags_sel.update()
                        neg_tags_sel.update()
                        ui.notify(f"Загружено {len(sorted_tags)} уникальных тегов (в списке ТОП-8000).", type='positive')

                    ui.button('🔄 Загрузить доступные теги из БД', on_click=load_available_tags).props('outline color=pink size=sm').classes('w-full')

                    # --- БЛОК LAZY ПОИСКА ---
                    ui.label('Частичное совпадение (Lazy Search)').classes('text-sm font-bold text-green-400 mt-2')
                    lazy_tags_input = ui.input('Например: girl black hair', value=cfg.get('lazy_tags', '')).classes('w-full')

                    # --- БЛОК ПОЗИТИВНЫХ ТЕГОВ ---
                    with ui.row().classes('w-full items-center justify-between mt-2 mb-[-12px]'):
                        ui.label('Включая (Positive - AND)').classes('text-sm font-bold text-blue-400')
                        ui.button('Очистить всё', on_click=lambda: pos_tags_sel.set_value([])).props('flat dense size=sm color=red')
                    
                    # Свойство hide-selected скроет теги внутри поля
                    pos_tags_sel = ui.select([], multiple=True, with_input=True, value=cfg.get('pos_tags',[])).classes('w-full').props('hide-selected new-value-mode=add-unique')
                    pos_tags_container = ui.row().classes('w-full gap-1 mt-1')
                    
                    def remove_pos_tag(tag):
                        pos_tags_sel.set_value([t for t in pos_tags_sel.value if t != tag])

                    def update_pos_tags(e=None):
                        pos_tags_container.clear()
                        with pos_tags_container:
                            for tag in pos_tags_sel.value:
                                ui.button(f"{tag} ✖", on_click=lambda _, t=tag: remove_pos_tag(t)) \
                                    .props('dense size=sm outline color=blue-300 no-caps') \
                                    .classes('rounded-full px-2 py-0 min-h-0 text-xs bg-blue-900/30')
                    
                    pos_tags_sel.on_value_change(update_pos_tags)
                    update_pos_tags()

                    # --- БЛОК НЕГАТИВНЫХ ТЕГОВ ---
                    with ui.row().classes('w-full items-center justify-between mt-4 mb-[-12px]'):
                        ui.label('Исключая (Negative - NOT)').classes('text-sm font-bold text-pink-400')
                        ui.button('Очистить всё', on_click=lambda: neg_tags_sel.set_value([])).props('flat dense size=sm color=red')
                        
                    neg_tags_sel = ui.select([], multiple=True, with_input=True, value=cfg.get('neg_tags',[])).classes('w-full').props('hide-selected new-value-mode=add-unique')
                    neg_tags_container = ui.row().classes('w-full gap-1 mt-1')

                    def remove_neg_tag(tag):
                        neg_tags_sel.set_value([t for t in neg_tags_sel.value if t != tag])

                    def update_neg_tags(e=None):
                        neg_tags_container.clear()
                        with neg_tags_container:
                            for tag in neg_tags_sel.value:
                                ui.button(f"{tag} ✖", on_click=lambda _, t=tag: remove_neg_tag(t)) \
                                    .props('dense size=sm outline color=pink-300 no-caps') \
                                    .classes('rounded-full px-2 py-0 min-h-0 text-xs bg-pink-900/30')
                                
                    neg_tags_sel.on_value_change(update_neg_tags)
                    update_neg_tags()
                    
                    tags_threshold = ui.number('Порог уверенности (0.1 - 1.0)', value=cfg.get('tags_threshold', 0.4), format='%.2f', step=0.05).classes('w-full mt-4')
                    chk_txt_tags = ui.checkbox('Сохранять .txt файл с тегами при копировании', value=cfg.get('chk_txt_tags', True)).classes('text-sm text-gray-300 w-full')

                    with ui.expansion('Тонкие настройки', icon='tune').classes('w-full bg-gray-800/50 rounded-lg border border-gray-700 mt-2'):
                        with ui.row().classes('w-full gap-2 px-2 pt-2'):
                            tags_batch_size = ui.number('Батч', value=cfg.get('tags_batch_size', 8), format='%.0f').classes('w-[30%]').tooltip('Сколько картинок за один прогон GPU. Если GPU недогружен — узкое место в декоде/подготовке, а не в батче')
                            tags_video_frames = ui.number('Кадры', value=cfg.get('tags_video_frames', 4), format='%.0f').classes('w-[30%]').tooltip('Сколько кадров брать из каждого видео')
                            tags_max_cap = ui.number('Кап разрешения, px (0 = выкл)', value=cfg.get('tags_max_cap', 2048), format='%.0f').classes('w-[34%]').tooltip('Если сторона картинки больше капа — после декода она ужимается целочисленно (быстро). PNG/WebP декодируются целиком и на гигантских файлах тормозят; JPEG и так декодируется уменьшенным. На теги почти не влияет — модели всё равно видят 448px')
                        ui.label('Кап разрешения ускоряет тегирование огромных картинок (декод PNG всё равно полный, но ресайз дешевеет; JPEG распаковывается уменьшенным автоматически).').classes('text-[10px] text-gray-500 px-2 pb-2')

                async def index_tags_action():
                    save_config({
                        'tags_dir': tags_dir.value, 'chk_img_tags': chk_img_tags.value, 'chk_vid_tags': chk_vid_tags.value,
                        'tags_model': tags_model_sel.value, 'tags_batch_size': tags_batch_size.value,
                        'tags_video_frames': tags_video_frames.value, 'tags_max_cap': tags_max_cap.value
                    })
                    if not tags_dir.value: return ui.notify("Укажите папку!", type='warning')
                    
                    state.is_processing = True
                    search_engine.cancel_flag = False
                    btn_index_tags.disable()
                    btn_search_tags.disable()
                    
                    search_engine._unload_embedding_model()
                    aesthetic_engine.unload()
                    nsfw_engine.unload()
                    face_engine.unload()
                    
                    exts =[]
                    if chk_img_tags.value: exts.extend(SUPPORTED_IMAGES)
                    if chk_vid_tags.value: exts.extend(SUPPORTED_VIDEOS)

                    def bg_task():
                        try:
                            state.add_log(f"Индексация тегов для папки: '{tags_dir.value}'")
                            tag_engine.batch_size = int(tags_batch_size.value)
                            tag_engine.video_frames = int(tags_video_frames.value)
                            tag_engine.max_cap = max(0, int(tags_max_cap.value or 0))
                            tag_engine.evaluate_media(tags_dir.value, tags_model_sel.value, tuple(exts))
                            state.add_log("✅ Индексация тегов завершена!")
                        except Exception as e: state.add_log(f"❌ Ошибка: {e}")
                        finally:
                            state.status_text = "Готово!"
                            state.progress = 1.0
                            state.is_processing = False

                    await run.io_bound(bg_task)
                    btn_index_tags.enable()
                    btn_search_tags.enable()

                async def search_tags_action():
                    save_config({
                        'tags_dir': tags_dir.value, 'pos_tags': pos_tags_sel.value, 'neg_tags': neg_tags_sel.value,
                        'tags_threshold': tags_threshold.value, 'chk_txt_tags': chk_txt_tags.value,
                        'lazy_tags': lazy_tags_input.value
                    })
                    if not tags_dir.value: return ui.notify("Укажите папку!", type='warning')
                    
                    state.is_processing = True
                    btn_search_tags.disable()
                    state.tags_base_dir = tags_dir.value
                    state.tags_results.clear()
                    state.sel_tags.clear()
                    state.tags_page = 1
                    tags_gallery_ui.refresh()
                    
                    dir_val = tags_dir.value
                    thres_val = float(tags_threshold.value)
                    pos_val = set(pos_tags_sel.value)
                    neg_val = set(neg_tags_sel.value)
                    lazy_val = lazy_tags_input.value.strip().lower()
                    cache_key = f"{tags_model_sel.value}_{int(tags_video_frames.value)}"
                    
                    exts =[]
                    if chk_img_tags.value: exts.extend(SUPPORTED_IMAGES)
                    if chk_vid_tags.value: exts.extend(SUPPORTED_VIDEOS)

                    def process_search(directory, extensions, key, thres, pos, neg, lazy_str):
                        all_files = search_engine._gather_files(directory, tuple(extensions))
                        path_to_hash = search_engine.db_cache.get_or_create_hashes(all_files)
                        hash_to_path = {h: p for p, h in path_to_hash.items()}
                        
                        c = search_engine.db_cache.conn.cursor()
                        c.execute("SELECT hash, tags FROM tags_cache WHERE model=?", (key,))
                        db_data = c.fetchall()
                        
                        res = []
                        lazy_words =[w for w in lazy_str.replace(',', ' ').split() if w] if lazy_str else[]
                        
                        for row in db_data:
                            h, tags_json = row[0], row[1]
                            if h not in hash_to_path or not tags_json: continue
                            path = hash_to_path[h]
                            
                            tags = json.loads(tags_json)
                            valid = True
                            
                            # 1. Точные позитивные теги (AND)
                            for pt in pos:
                                if pt not in tags or tags[pt] < thres:
                                    valid = False; break
                            if not valid: continue
                            
                            # 2. Точные негативные теги (NOT)
                            for nt in neg:
                                if nt in tags and tags[nt] >= thres:
                                    valid = False; break
                            if not valid: continue
                            
                            # 3. Lazy Search (Частичное совпадение)
                            lazy_score = 0.0
                            if lazy_words:
                                # Оставляем теги выше порога, заменяем '_' на пробел для гибкости поиска
                                valid_tags_dict = {t.lower().replace('_', ' '): prob for t, prob in tags.items() if prob >= thres}
                                # Объединяем все теги изображения в единую строку для сверхбыстрого поиска
                                joined_tags = " | ".join(valid_tags_dict.keys())
                                
                                # Проверяем, что ВСЕ введенные слова (girl, black, hair) присутствуют в тегах
                                for w in lazy_words:
                                    if w not in joined_tags:
                                        valid = False
                                        break
                                if not valid: continue
                                
                                # Подсчитываем Score: суммируем вероятности тех тегов, внутри которых нашлись наши lazy слова
                                matched_probs =[prob for t, prob in valid_tags_dict.items() if any(w in t for w in lazy_words)]
                                if matched_probs:
                                    lazy_score = sum(matched_probs)
                            
                            # Итоговый Score для сортировки
                            if pos:
                                score = sum([tags[pt] for pt in pos]) + lazy_score
                            elif lazy_words:
                                score = lazy_score
                            else:
                                score = max(tags.values()) if tags else 0
                                
                            res.append((score, path, tags))
                            
                        res.sort(key=lambda x: x[0], reverse=True)
                        return res

                    # Вызов функции в отдельном потоке (передаем lazy_val)
                    res = await run.io_bound(process_search, dir_val, exts, cache_key, thres_val, pos_val, neg_val, lazy_val)
                    
                    state.tags_results = res
                    state.sel_tags = {p: False for s, p, t in res}
                    state.status_text = "Применение фильтров и рендеринг..."
                    state.is_processing = False
                    tags_gallery_ui.refresh()
                    btn_search_tags.enable()
                    state.status_text = "Готово!"
                    
                with ui.row().classes('w-full p-4 pt-2 shrink-0 border-t border-gray-800 bg-gray-900 z-10 gap-2'):
                    btn_index_tags = ui.button('🔍 Индексировать', on_click=index_tags_action).classes('w-full bg-gray-700 hover:bg-gray-600 font-bold')
                    btn_search_tags = ui.button('🎯 Искать', on_click=search_tags_action).classes('w-full bg-pink-700 hover:bg-pink-600 font-bold')

            with ui.column().classes('flex-1 w-0 bg-gray-900 rounded-xl border border-gray-800 overflow-hidden h-full relative p-0'):
                await tags_gallery_ui()

        # ВКЛАДКА 6: ИНДЕКСАТОР (Кэш)
        with ui.tab_panel(tab_cache).classes('w-full h-[calc(100vh-115px)] p-8 flex flex-col items-center overflow-y-auto pb-24'):
            with ui.card().classes('w-full max-w-[600px] p-6 flex flex-col gap-4 bg-gray-900 border border-gray-800 shrink-0 mb-12 mt-4'):
                ui.label('Массовая Индексация (Предкэширование)').classes('text-xl font-bold text-blue-400')
                ui.label('Используйте это, чтобы заранее проанализировать всю папку без необходимости выполнять сам поиск. Это сохранит все нейросетевые признаки в базу данных.').classes('text-gray-400 text-sm')
                
                with ui.row().classes('w-full items-center gap-2 mt-2'):
                    cache_dir = ui.input('Папка для индексации', value=cfg.get('cache_dir', '')).classes('flex-grow')
                    ui.button(icon='folder', on_click=lambda: _spawn(select_folder(cache_dir))).props('flat round dense')
                    ui.button(icon='delete_sweep', on_click=lambda: clear_folder_cache(cache_dir.value)).props('flat round dense text-color=red').tooltip('Очистить индекс файлов папки')
                
                with ui.row().classes('w-full gap-2 border-b border-gray-800 pb-4'):
                    chk_cache_img = ui.checkbox('Картинки', value=cfg.get('chk_cache_img', True))
                    chk_cache_vid = ui.checkbox('Видео', value=cfg.get('chk_cache_vid', True))
                    chk_cache_txt = ui.checkbox('Текст (только для поиска)', value=cfg.get('chk_cache_txt', False))

                ui.label('Выберите, что кэшировать:').classes('font-bold mt-2')
                
                chk_cache_search = ui.checkbox('Умный Поиск (Qwen Embeddings)', value=cfg.get('chk_cache_search', True)).classes('text-md font-bold text-blue-300')
                with ui.row().classes('w-full pl-6 pr-6 items-center gap-2').bind_visibility_from(chk_cache_search, 'value'):
                    emb_model_cache = ui.select(ALL_EMBEDDING_MODELS, value=cfg.get('emb_model', 'Qwen/Qwen3-VL-Embedding-2B')).classes('flex-1').tooltip('NSFW-вариант кэшируется отдельно от SFW-моделей')
                    cache_search_quant = ui.select(['None', '8-bit', '4-bit'], value=cfg.get('search_quant_mode', 'None'), label='Квант').classes('w-24')
                
                chk_cache_aes = ui.checkbox('Оценка Эстетики', value=cfg.get('chk_cache_aes', True)).classes('text-md font-bold text-yellow-300')
                with ui.row().classes('w-full pl-6 pr-6 items-center gap-2').bind_visibility_from(chk_cache_aes, 'value'):
                    cache_aes_quant = ui.select(['None', '8-bit', '4-bit'], value=cfg.get('aes_quant_mode', 'None'), label='Квант').classes('w-24')
                
                chk_cache_nsfw = ui.checkbox('NSFW Детектор', value=cfg.get('chk_cache_nsfw', True)).classes('text-md font-bold text-red-300')
                with ui.row().classes('w-full pl-6 pr-6 items-center gap-2').bind_visibility_from(chk_cache_nsfw, 'value'):
                    nsfw_model_cache = ui.select(['prithivMLmods/siglip2-x256-explicit-content', 'strangerguardhf/nsfw-image-detection'], value=cfg.get('nsfw_model', 'prithivMLmods/siglip2-x256-explicit-content')).classes('flex-1')
                    cache_nsfw_quant = ui.select(['None', '8-bit', '4-bit'], value=cfg.get('nsfw_quant_mode', 'None'), label='Квант').classes('w-24')

                chk_cache_tags = ui.checkbox('Тегирование (Danbooru)', value=cfg.get('chk_cache_tags', True)).classes('text-md font-bold text-pink-300')
                with ui.row().classes('w-full pl-6 pr-6 items-center gap-2').bind_visibility_from(chk_cache_tags, 'value'):
                    tags_model_cache = ui.select([
                        'Camais03/camie-tagger-v2', 'SmilingWolf/wd-vit-tagger-v3',
                        'SmilingWolf/wd-vit-large-tagger-v3', 'SmilingWolf/wd-eva02-large-tagger-v3',
                        'SmilingWolf/wd-swinv2-tagger-v3', 'SmilingWolf/wd-convnext-tagger-v3', 'fancyfeast/joytag'
                    ], value=cfg.get('tags_model', 'Camais03/camie-tagger-v2')).classes('flex-1').tooltip(
                        'camie-v2: максимум качества — 70.5к тегов (персонажи/серии/игры), ~2× медленнее WD (789 МБ). | '
                        'wd-vit-v3: САМЫЙ БЫСТРЫЙ (379 МБ, F1 0.440). | wd-vit-large-v3: почти EVA02 (F1 0.467). | '
                        'wd-eva02-large-v3: лучший из WD (F1 0.477), САМЫЙ МЕДЛЕННЫЙ (1.26 ГБ). | joytag: свои теги (366 МБ). Кэш тегов у каждой модели свой.')

                chk_cache_face = ui.checkbox('Поиск по лицу (InsightFace)', value=cfg.get('chk_cache_face', False)).classes('text-md font-bold text-teal-300')

                with ui.expansion('Единые тонкие настройки', icon='tune').classes('w-full bg-gray-800/50 rounded-lg border border-gray-700 mt-4'):
                    with ui.row().classes('w-full gap-4 px-4 pt-4'):
                        cache_batch_size = ui.number('Размер Батча', value=cfg.get('batch_size', 16), format='%.0f').classes('flex-1')
                        cache_video_frames = ui.number('Кадров видео', value=cfg.get('video_frames', 4), format='%.0f').classes('flex-1')
                    with ui.row().classes('w-full gap-4 px-4 pb-2'):
                        cache_max_dim = ui.number('Лимит разрешения (размер)', value=cfg.get('emb_size', 512), format='%.0f').classes('flex-1')
                    with ui.row().classes('w-full px-4 pb-4 items-center gap-2'):
                        chk_verify_mtime = ui.checkbox('Проверять изменения файлов (mtime+размер)', value=cfg.get('verify_mtime', False))
                        ui.label('Защита от замены контента по тому же пути (файл перезаписали/перекодировали): известные пути сверяются по os.stat (дёшево, без чтения файлов), изменившиеся перехешируются. Выключите на HDD/сети для максимальной скорости.').classes('text-[10px] text-gray-500')
                
                with ui.expansion('Оптимизация памяти (ОЗУ)', icon='memory').classes('w-full bg-gray-800/50 rounded-lg border border-gray-700 mt-2'):
                    with ui.column().classes('w-full gap-2 px-4 py-4'):
                        ui.label('Эти настройки предотвращают вылет программы (OOM) при больших папках.').classes('text-gray-400 text-xs')
                        use_ram_compression = ui.checkbox('Сжатие кэша в ОЗУ', value=cfg.get('use_ram_compression', False)).classes('text-sm text-green-400 font-bold')
                        ui.label('Блочная архитектура (Радикально спасает ОЗУ)').classes('font-bold text-sm mt-2')
                        cache_chunk_size = ui.number('Размер блока файлов (0 = выключено, рекомендуемое = 2000)', value=cfg.get('cache_chunk_size', 2000), format='%.0f').classes('w-full')

                async def run_cache_action():
                    save_config({
                        'cache_dir': cache_dir.value, 'chk_cache_img': chk_cache_img.value, 
                        'chk_cache_vid': chk_cache_vid.value, 'chk_cache_txt': chk_cache_txt.value,
                        'chk_cache_search': chk_cache_search.value, 'chk_cache_aes': chk_cache_aes.value, 
                        'chk_cache_nsfw': chk_cache_nsfw.value, 'chk_cache_face': chk_cache_face.value,
                        'chk_cache_tags': chk_cache_tags.value,
                        'search_quant_mode': cache_search_quant.value, 'aes_quant_mode': cache_aes_quant.value,
                        'nsfw_quant_mode': cache_nsfw_quant.value,
                        'use_ram_compression': use_ram_compression.value, 'cache_chunk_size': cache_chunk_size.value,
                        # Персист модели и тонких настроек: после рестарта селект модели не
                        # сбрасывается молча на базовую (сброс = другой ключ кэша = переиндексация).
                        'emb_model': emb_model_cache.value, 'emb_size': int(cache_max_dim.value),
                        'video_frames': int(cache_video_frames.value), 'batch_size': int(cache_batch_size.value),
                        # Опция проверки замены контента (mtime+размер) — переживает рестарт
                        'verify_mtime': chk_verify_mtime.value
                    })
                    if not cache_dir.value: return ui.notify("Укажите папку!", type='warning')
                    
                    state.is_processing = True
                    search_engine.cancel_flag = False
                    btn_cache.disable()
                    
                    def bg_task():
                        try:
                            state.add_log(f"Начало полного цикла кэширования для директории: '{cache_dir.value}'")
                            
                            # Настройка ОЗУ-кэшера (Вариант 1)
                            media_cache.enabled = True
                            media_cache.compress = use_ram_compression.value
                            chunk_size = int(cache_chunk_size.value)
                            
                            exts_search =[]
                            if chk_cache_img.value: exts_search.extend(SUPPORTED_IMAGES)
                            if chk_cache_vid.value: exts_search.extend(SUPPORTED_VIDEOS)
                            if chk_cache_txt.value: exts_search.extend(SUPPORTED_TEXTS)
                            
                            exts_media =[]
                            if chk_cache_img.value: exts_media.extend(SUPPORTED_IMAGES)
                            if chk_cache_vid.value: exts_media.extend(SUPPORTED_VIDEOS)

                            search_engine.emb_size = int(cache_max_dim.value)
                            search_engine.video_frames = int(cache_video_frames.value)
                            search_engine.quant_mode = cache_search_quant.value
                            # Опция mtime-проверки применяется на лету (и уже сохранена в config.json)
                            search_engine.db_cache.verify_mtime = chk_verify_mtime.value
                            
                            aesthetic_engine.batch_size = int(cache_batch_size.value)
                            aesthetic_engine.max_dim = int(cache_max_dim.value)
                            aesthetic_engine.video_frames = int(cache_video_frames.value)
                            aesthetic_engine.quant_mode = cache_aes_quant.value
                            
                            nsfw_engine.batch_size = int(cache_batch_size.value)
                            nsfw_engine.max_dim = int(cache_max_dim.value)
                            nsfw_engine.video_frames = int(cache_video_frames.value)
                            nsfw_engine.quant_mode = cache_nsfw_quant.value
                            
                            tag_engine.batch_size = max(1, int(cache_batch_size.value) // 2) # Теггеры едят больше VRAM, чуть урежем
                            tag_engine.video_frames = int(cache_video_frames.value)
                            tag_engine.max_cap = max(0, int(cfg.get('tags_max_cap', 2048) or 0))

                            face_engine.batch_size = int(cache_batch_size.value)

                            all_allowed_exts = tuple(set(exts_search + exts_media))
                            all_files_for_index = search_engine._gather_files(cache_dir.value, all_allowed_exts)
                            
                            if not all_files_for_index:
                                state.add_log("⚠️ Не найдено подходящих файлов для кэширования.")
                                return

                            if chunk_size > 0:
                                chunks =[all_files_for_index[i:i + chunk_size] for i in range(0, len(all_files_for_index), chunk_size)]
                            else:
                                chunks =[all_files_for_index]
                            _cache_meter = _SpeedMeter(len(all_files_for_index), "Индексатор (кэш)", tab="Cache")

                            state.add_log(f"Всего файлов: {len(all_files_for_index)}. Разобьем на {len(chunks)} блок(ов).")

                            for idx, chunk in enumerate(chunks):
                                _cache_meter.tick(len(chunk))
                                if search_engine.cancel_flag: break
                                if len(chunks) > 1:
                                    state.add_log(f"🔄 === ОБРАБОТКА БЛОКА {idx+1}/{len(chunks)} ({len(chunk)} файлов) === 🔄")
                                
                                # Очистка кэша ОЗУ перед каждым новым блоком (Вариант 3)
                                media_cache.clear()

                                if chk_cache_search.value and not search_engine.cancel_flag:
                                    if len(chunks) > 1: state.add_log(f"-> Блок {idx+1}: Кэширование Умного поиска")
                                    else: state.add_log(f"-> Этап 1: Кэширование Умного поиска")
                                    nsfw_engine.unload()
                                    aesthetic_engine.unload()
                                    face_engine.unload()
                                    tag_engine.unload()
                                    search_engine.build_cache(cache_dir.value, emb_model_cache.value, int(cache_batch_size.value), tuple(exts_search), override_files=chunk)
                                    
                                if chk_cache_aes.value and not search_engine.cancel_flag:
                                    if len(chunks) > 1: state.add_log(f"-> Блок {idx+1}: Оценка Эстетики")
                                    else: state.add_log(f"-> Этап 2: Оценка Эстетики")
                                    search_engine._unload_embedding_model()
                                    nsfw_engine.unload()
                                    face_engine.unload()
                                    tag_engine.unload()
                                    aesthetic_engine.evaluate_media(cache_dir.value, tuple(exts_media), override_files=chunk)
                                    
                                if chk_cache_nsfw.value and not search_engine.cancel_flag:
                                    if len(chunks) > 1: state.add_log(f"-> Блок {idx+1}: NSFW Детектор")
                                    else: state.add_log(f"-> Этап 3: NSFW Детектор")
                                    search_engine._unload_embedding_model()
                                    aesthetic_engine.unload()
                                    face_engine.unload()
                                    tag_engine.unload()
                                    nsfw_engine.evaluate_media(cache_dir.value, nsfw_model_cache.value, tuple(exts_media), override_files=chunk)

                                if chk_cache_tags.value and not search_engine.cancel_flag:
                                    if len(chunks) > 1: state.add_log(f"-> Блок {idx+1}: Тегирование (Danbooru)")
                                    else: state.add_log(f"-> Этап 4: Тегирование (Danbooru)")
                                    search_engine._unload_embedding_model()
                                    aesthetic_engine.unload()
                                    face_engine.unload()
                                    nsfw_engine.unload()
                                    tag_engine.evaluate_media(cache_dir.value, tags_model_cache.value, tuple(exts_media), override_files=chunk)

                                if chk_cache_face.value and not search_engine.cancel_flag:
                                    if len(chunks) > 1: state.add_log(f"-> Блок {idx+1}: Кэширование Лиц (InsightFace)")
                                    else: state.add_log(f"-> Этап 5: Кэширование Лиц (InsightFace)")
                                    search_engine._unload_embedding_model()
                                    aesthetic_engine.unload()
                                    nsfw_engine.unload()
                                    tag_engine.unload()
                                    face_engine.build_cache(cache_dir.value, tuple(exts_media), override_files=chunk)

                            _cache_meter.finish()
                            state.add_log("🎉 Полная индексация успешно завершена!")
                        except Exception as e: state.add_log(f"❌ Ошибка индексации: {e}")
                        finally:
                            media_cache.enabled = False
                            media_cache.compress = False
                            media_cache.clear()
                            state.is_processing = False
                            state.progress = 1.0
                            state.status_text = "Готово!"

                    await run.io_bound(bg_task)
                    btn_cache.enable()

                btn_cache = ui.button('🚀 Запустить полное кэширование', on_click=run_cache_action).classes('w-full bg-blue-600 hover:bg-blue-500 font-bold text-lg mt-4')
        
        # ВКЛАДКА: ДУБЛИКАТЫ
        with ui.tab_panel(tab_dupes).classes('w-full h-[calc(100vh-115px)] p-4 flex flex-row flex-nowrap items-stretch gap-4'):
            with ui.column().classes('w-[350px] shrink-0 bg-gray-900 rounded-xl border border-gray-800 shadow-lg flex flex-col overflow-hidden p-0 gap-0'):
                with ui.row().classes('w-full p-4 pb-2 shrink-0 border-b border-gray-800 bg-gray-900 z-10'):
                    ui.label('Поиск дубликатов').classes('text-lg font-bold')
                
                with ui.column().classes('w-full flex-1 overflow-y-auto p-4 gap-2 min-h-0'):
                    with ui.row().classes('w-full items-start gap-1 flex-nowrap'):
                        dupes_dir = ui.textarea('Папки (каждая с новой строки)', value=cfg.get('dupes_dir', '')).classes('flex-grow').props('rows=3')
                        with ui.column().classes('gap-0 pt-2'):
                            ui.button(icon='create_new_folder', on_click=lambda: _spawn(select_folder_multi(dupes_dir))).props('flat round dense').tooltip('Добавить папку')
                            ui.button(icon='delete_sweep', on_click=lambda: clear_folder_cache_multi(dupes_dir.value)).props('flat round dense text-color=red').tooltip('Очистить кэш')
                    
                    saved_dupes_mode = cfg.get('dupes_mode', 'Точные (Быстрый Хеш)')
                    if saved_dupes_mode == 'Похожие картинки (pHash)':  # Миграция со старого конфига
                        saved_dupes_mode = 'Похожие картинки и ВИДЕО (pHash)'
                        
                    dupes_mode = ui.select(['Точные (Быстрый Хеш)', 'Похожие картинки и ВИДЕО (pHash)'], value=saved_dupes_mode, label='Режим поиска').classes('w-full mt-2 text-lg font-bold')
                    phash_threshold = ui.number('Порог СХОЖЕСТИ (0-15, больше = шире допуск)', value=cfg.get('phash_threshold', 4), format='%.0f').classes('w-full mt-2 text-orange-400 font-bold')
                    
                    dupes_video_frames = ui.select([
                        '1 кадр (Самое начало 0%)',
                        '1 кадр (Середина 50%)',
                        '3 кадра (0%, 50%, 100%)',
                        '5 кадров (Равномерно)',
                        '10 кадров (Равномерно)'
                    ], value=cfg.get('dupes_video_frames', '3 кадра (0%, 50%, 100%)'), label='Глубина анализа видео (pHash)').classes('w-full mt-2 font-bold text-orange-300')
                    
                    with ui.row().classes('w-full gap-2 mt-2 mb-2'):
                        chk_img_dupes = ui.checkbox('Картинки', value=cfg.get('chk_img_dupes', True))
                        chk_vid_dupes = ui.checkbox('Видео', value=cfg.get('chk_vid_dupes', True))

                    def update_dupes_visibility(e=None):
                        is_phash = (dupes_mode.value != 'Точные (Быстрый Хеш)')
                        phash_threshold.set_visibility(is_phash)
                        dupes_video_frames.set_visibility(is_phash)
                        
                    dupes_mode.on_value_change(update_dupes_visibility)
                    update_dupes_visibility()

                async def execute_dupes_action(action='copy'):
                    selected_paths = [p for p, checked in state.sel_dupes.items() if checked]
                    if not selected_paths: return safe_notify(state.page_client, 'Ничего не выбрано!', type='warning')
                        
                    base_dest = await run.io_bound(pick_folder_native)
                    if not base_dest: return
                    
                    safe_notify(state.page_client, f"Начато {action} для дубликатов...", type='info')

                    def _process_dupes_files():
                        success = 0
                        moved_paths = set()
                        
                        for group in state.dupes_results:
                            group_name = group["name"]
                            dest_folder = os.path.join(base_dest, group_name)
                            
                            for path in group["paths"]:
                                if state.sel_dupes.get(path):
                                    os.makedirs(dest_folder, exist_ok=True)
                                    fname = os.path.basename(path)
                                    dest = os.path.join(dest_folder, fname)
                                    
                                    # Защита, если исходный файл и цель совпадают
                                    if os.path.abspath(path) == os.path.abspath(dest):
                                        continue
                                    
                                    try:
                                        if action == 'copy':
                                            shutil.copy2(path, dest)
                                        else:
                                            shutil.move(path, dest)
                                            moved_paths.add(path)
                                        success += 1
                                    except Exception as e: state.add_log(f"Ошибка {path}: {e}")
                        return success, moved_paths
                        
                    success, moved_paths = await run.io_bound(_process_dupes_files)
                                    
                    safe_notify(state.page_client, f'Успешно {action}: {success} файлов', type='positive')
                    
                    if action == 'move' and moved_paths:
                        # Files left the tab: cached physical-filter sets are stale
                        if getattr(state, '_phys_filter_memo', None) is not None:
                            _bump_phys_memo()
                        # Быстрый рендер: удаляем карточки перемещённых файлов из DOM
                        if state.fast_group_cards and getattr(state, 'dupes_strips', None):
                            for p in moved_paths:
                                await ui.run_javascript(
                                    'document.querySelectorAll(\'.dupe-card[data-path="' + p.replace('"', '\\\\"') + '"]\')'
                                    '.forEach(function(c){ c.parentNode && c.parentNode.removeChild(c); });')
                            state.dupes_rendered_sel = {k: v for k, v in state.dupes_rendered_sel.items() if k not in moved_paths}
                        new_dupes =[]
                        for g in state.dupes_results:
                            new_g = [item for item in g["paths"] if item not in moved_paths]
                            # Оставляем группу, только если в ней все еще есть с чем сравнивать (больше 1 файла)
                            if len(new_g) > 1: new_dupes.append({"name": g["name"], "paths": new_g})
                        state.dupes_results = new_dupes
                        # Перемещённые пути больше не существуют здесь: чистим и карту
                        # выделения, иначе следующее «Копировать/Переместить/Удалить
                        # по группам» действует на несуществующие файлы
                        # (delete_items чистит sel-словарь так же).
                        for p in moved_paths:
                            state.sel_dupes.pop(p, None)
                        await _await_refreshable(_refresh_dupes_gallery())

                async def run_dupes_action():
                    save_config({
                        'dupes_dir': dupes_dir.value, 'dupes_mode': dupes_mode.value,
                        'phash_threshold': phash_threshold.value, 'dupes_video_frames': dupes_video_frames.value,
                        'chk_img_dupes': chk_img_dupes.value, 'chk_vid_dupes': chk_vid_dupes.value
                    })
                    if not dupes_dir.value: return ui.notify("Укажите папки!", type='warning')
                    
                    state.is_processing = True
                    search_engine.cancel_flag = False
                    state.dupes_results.clear()
                    state.sel_dupes.clear()
                    setattr(state, 'dupes_page', 1)
                    dupes_gallery_ui.refresh()
                    btn_dupes.disable()
                    
                    exts =[]
                    if chk_img_dupes.value: exts.extend(SUPPORTED_IMAGES)
                    if chk_vid_dupes.value: exts.extend(SUPPORTED_VIDEOS)

                    def bg_task():
                        try:
                            state.add_log(f"Запуск поиска дубликатов. Режим: {dupes_mode.value}")
                            if dupes_mode.value == 'Точные (Быстрый Хеш)':
                                res = dupes_engine.find_exact(dupes_dir.value, tuple(exts))
                            else:
                                res = dupes_engine.find_similar(dupes_dir.value, tuple(exts), int(phash_threshold.value), dupes_video_frames.value)
                                
                            formatted_res =[{"name": f"Group_{idx+1:03d}", "paths": g} for idx, g in enumerate(res)]
                            state.dupes_results = formatted_res
                            for group in formatted_res:
                                for p in group["paths"]:
                                    state.sel_dupes[p] = False
                                    
                            state.add_log(f"✅ Поиск дубликатов завершен! Найдено групп: {len(res)}")
                        except Exception as e: 
                            state.add_log(f"❌ Ошибка поиска дубликатов: {e}")
                        finally:
                            state.status_text = "Применение фильтров и рендеринг..."
                            state.progress = 1.0
                            state.is_processing = False

                    await run.io_bound(bg_task)
                    # Await the async re-render: a fire-and-forget refresh of an
                    # ASYNC refreshable detaches the coroutine and swallows its
                    # exceptions — that is how the dupes tab ended up blank.
                    await _await_refreshable(_refresh_dupes_gallery())
                    btn_dupes.enable()
                    state.status_text = "Готово!"
                    
                with ui.row().classes('w-full p-4 pt-2 shrink-0 border-t border-gray-800 bg-gray-900 z-10'):
                    btn_dupes = ui.button('👯 Найти Дубликаты', on_click=run_dupes_action).classes('w-full bg-orange-700 hover:bg-orange-600 font-bold text-lg')

            with ui.column().classes('flex-1 w-0 bg-gray-900 rounded-xl border border-gray-800 overflow-hidden h-full relative p-0'):
                await dupes_gallery_ui()
        # ВКЛАДКА: AI КЛАСТЕРИЗАЦИЯ
        with ui.tab_panel(tab_cluster).classes('w-full h-[calc(100vh-115px)] p-4 flex flex-row flex-nowrap items-stretch gap-4'):
            with ui.column().classes('w-[350px] shrink-0 bg-gray-900 rounded-xl border border-gray-800 shadow-lg flex flex-col overflow-hidden p-0 gap-0'):
                with ui.row().classes('w-full p-4 pb-2 shrink-0 border-b border-gray-800 bg-gray-900 z-10'):
                    ui.label('Магия Кластеризации').classes('text-lg font-bold')
                
                with ui.column().classes('w-full flex-1 overflow-y-auto p-4 gap-2 min-h-0'):
                    ui.label('ВНИМАНИЕ: Сначала проиндексируйте файлы через "Умный поиск" или "Индексатор" (Умный поиск + Тегирование).').classes('text-xs text-orange-400 font-bold mb-2')
                    
                    with ui.row().classes('w-full items-start gap-1 flex-nowrap'):
                        cluster_dir = ui.textarea('Папки (с новой строки)', value=cfg.get('cluster_dir', '')).classes('flex-grow').props('rows=2')
                        with ui.column().classes('gap-0 pt-2'):
                            ui.button(icon='create_new_folder', on_click=lambda: _spawn(select_folder_multi(cluster_dir))).props('flat round dense').tooltip('Добавить папку')
                            ui.button(icon='delete_sweep', on_click=lambda: clear_folder_cache_multi(cluster_dir.value)).props('flat round dense text-color=red').tooltip('Очистить кэш')
                    
                    cluster_algo = ui.select(['K-Means', 'DBSCAN'], value=cfg.get('cluster_algo', 'K-Means'), label='Алгоритм (K-Means - кол-во папок, DBSCAN - авто)').classes('w-full mt-2 font-bold')
                    cluster_k = ui.number('Желаемое кол-во папок (K-Means)', value=cfg.get('cluster_k', 10), format='%.0f').classes('w-full')
                    cluster_eps = ui.number('Чувствительность (DBSCAN 0.1 - 1.0)', value=cfg.get('cluster_eps', 0.4), format='%.2f', step=0.05).classes('w-full')
                    chk_eps_auto = ui.checkbox('Авто-eps (подобрать автоматически по k-distance)', value=cfg.get('cluster_eps_auto', False)).classes('w-full text-sm').tooltip('Автоподбор порога DBSCAN по «колену» k-distance кривой. Снимите галочку, чтобы задать Чувствительность вручную (старый метод)')
                    
                    with ui.row().classes('w-full gap-2 mt-2 mb-2'):
                        chk_img_cluster = ui.checkbox('Картинки', value=cfg.get('chk_img_cluster', True))
                        chk_vid_cluster = ui.checkbox('Видео', value=cfg.get('chk_vid_cluster', False))
                        
                    chk_align_domains = ui.checkbox('Слияние Картинка ↔ Видео (Сдвиг ИИ-векторов)', value=cfg.get('chk_align_domains', True)).classes('text-sm text-purple-300 font-bold mb-2').tooltip('Устраняет системную разницу в понимании нейросетью фото и видео, заставляя их попадать в одни папки')
                        
                    cluster_emb_model = ui.select(ALL_EMBEDDING_MODELS, value=cfg.get('cluster_emb_model', 'Qwen/Qwen3-VL-Embedding-2B'), label='Модель (из которой брать вектора)').classes('w-full text-xs')
                    cluster_emb_size = ui.number('Разрешение при кэше', value=cfg.get('emb_size', 512), format='%.0f').classes('w-full')

                    with ui.expansion('Тонкие настройки ИИ-Инференса (Если файлов нет в БД)', icon='tune').classes('w-full bg-gray-800/50 rounded-lg border border-gray-700 mt-2'):
                        with ui.row().classes('w-full gap-2 px-2 pt-2'):
                            cluster_batch_size = ui.number('Батч', value=cfg.get('cluster_batch_size', 16), format='%.0f').classes('w-[45%]')
                            cluster_video_frames = ui.number('Кадры видео', value=cfg.get('cluster_video_frames', 4), format='%.0f').classes('w-[45%]')
                        with ui.row().classes('w-full gap-2 px-2 pb-2'):
                            cluster_quant_mode = ui.select(['None', '8-bit', '4-bit'], value=cfg.get('cluster_quant_mode', 'None'), label='Квант').classes('w-[45%]')

                    def update_cluster_visibility(e=None):
                        is_kmeans = (cluster_algo.value == 'K-Means')
                        cluster_k.set_visibility(is_kmeans)
                        chk_eps_auto.set_visibility(not is_kmeans)
                        cluster_eps.set_visibility((not is_kmeans) and (not chk_eps_auto.value))
                        
                    cluster_algo.on_value_change(update_cluster_visibility)
                    chk_eps_auto.on_value_change(update_cluster_visibility)
                    update_cluster_visibility()

                async def execute_cluster_action(action='copy'):
                    selected_paths =[p for p, checked in state.sel_cluster.items() if checked]
                    if not selected_paths: return safe_notify(state.page_client, 'Ничего не выбрано!', type='warning')
                        
                    base_dest = await run.io_bound(pick_folder_native)
                    if not base_dest: return
                    
                    safe_notify(state.page_client, f"Начато {action} для кластеров...", type='info')

                    def _process_cluster_files():
                        success = 0
                        moved_paths = set()
                        
                        for cluster in state.cluster_results:
                            cluster_name = cluster["name"]
                            dest_folder = os.path.join(base_dest, cluster_name)
                            
                            for path in cluster["paths"]:
                                if state.sel_cluster.get(path):
                                    os.makedirs(dest_folder, exist_ok=True)
                                    fname = os.path.basename(path)
                                    dest = os.path.join(dest_folder, fname)
                                    
                                    # Защита, если исходный файл и цель совпадают
                                    if os.path.abspath(path) == os.path.abspath(dest):
                                        continue
                                    
                                    try:
                                        if action == 'copy':
                                            shutil.copy2(path, dest)
                                        else:
                                            shutil.move(path, dest)
                                            moved_paths.add(path)
                                        success += 1
                                    except Exception as e: state.add_log(f"Ошибка {path}: {e}")
                        return success, moved_paths
                        
                    success, moved_paths = await run.io_bound(_process_cluster_files)
                                    
                    safe_notify(state.page_client, f'Успешно {action}: {success} файлов', type='positive')
                    
                    if action == 'move' and moved_paths:
                        new_clusters =[]
                        for c in state.cluster_results:
                            new_paths = [item for item in c["paths"] if item not in moved_paths]
                            if new_paths: new_clusters.append({"name": c["name"], "paths": new_paths})
                        state.cluster_results = new_clusters
                        # Паранойя выделения, как на вкладке дубликатов: убираем
                        # перемещённые пути из sel_cluster.
                        for p in moved_paths:
                            state.sel_cluster.pop(p, None)
                        cluster_gallery_ui.refresh()

                async def run_cluster_action():
                    save_config({
                        'cluster_dir': cluster_dir.value, 'cluster_algo': cluster_algo.value,
                        'cluster_k': cluster_k.value, 'cluster_eps': cluster_eps.value,
                        'cluster_eps_auto': chk_eps_auto.value,
                        'chk_img_cluster': chk_img_cluster.value, 'chk_vid_cluster': chk_vid_cluster.value,
                        'cluster_emb_model': cluster_emb_model.value, 'chk_align_domains': chk_align_domains.value
                    })
                    if not cluster_dir.value: return ui.notify("Укажите папки!", type='warning')
                    
                    state.is_processing = True
                    search_engine.cancel_flag = False
                    state.cluster_results.clear()
                    state.sel_cluster.clear()
                    setattr(state, 'cluster_page', 1)
                    cluster_gallery_ui.refresh()
                    btn_cluster.disable()
                    
                    exts =[]
                    if chk_img_cluster.value: exts.extend(SUPPORTED_IMAGES)
                    if chk_vid_cluster.value: exts.extend(SUPPORTED_VIDEOS)

                    def bg_task():
                        try:
                            state.add_log(f"Начат процесс AI сортировки...")
                            # Освобождаем VRAM от моделей других движков: после тегирования
                            # ONNX-модель теггера держит гигабайты, и загрузке эмбеддера
                            # (Qwen3-VL-2B + LoRA) не хватает памяти — падает с CUDA OOM.
                            tag_engine.unload()
                            aesthetic_engine.unload()
                            nsfw_engine.unload()
                            face_engine.unload()
                            search_engine._unload_rerank_model()
                            res = cluster_engine.build_clusters(
                                cluster_dir.value, tuple(exts), cluster_algo.value,
                                int(cluster_k.value), float(cluster_eps.value),
                                cluster_emb_model.value, int(cluster_emb_size.value),
                                int(cluster_batch_size.value), int(cluster_video_frames.value), 
                                cluster_quant_mode.value, chk_align_domains.value,
                                eps_auto=bool(chk_eps_auto.value)
                            )
                            if getattr(cluster_engine, 'last_meter', None): cluster_engine.last_meter.finish()
                            state.cluster_results = res
                            for cluster in res:
                                for p in cluster["paths"]: state.sel_cluster[p] = False
                            state.add_log(f"✅ Кластеризация завершена! Сформировано папок: {len(res)}")
                        except Exception as e: state.add_log(f"❌ Ошибка: {e}")
                        finally:
                            state.status_text = "Применение фильтров и рендеринг..."
                            state.progress = 1.0
                            state.is_processing = False

                    await run.io_bound(bg_task)
                    cluster_gallery_ui.refresh()
                    btn_cluster.enable()
                    state.status_text = "Готово!"
                    
                with ui.row().classes('w-full p-4 pt-2 shrink-0 border-t border-gray-800 bg-gray-900 z-10'):
                    btn_cluster = ui.button('✨ Раскидать по папкам', on_click=run_cluster_action).classes('w-full bg-purple-700 hover:bg-purple-600 font-bold text-lg')

            @ui.refreshable
            async def cluster_gallery_ui():
                global _cluster_gallery_ref
                _cluster_gallery_ref = cluster_gallery_ui  # page-local -> module-level (harness)
                if not state.cluster_results:
                    ui.label("Здесь появятся сгруппированные нейросетью файлы...").classes("text-gray-400 m-4")
                    return
                
                await asyncio.sleep(0.001)

                # --- ПРИМЕНЕНИЕ ФИЗ. ФИЛЬТРОВ ---
                all_paths_in_clusters = [p for c in state.cluster_results for p in c["paths"]]
                valid_paths = await get_physically_valid_paths_async(all_paths_in_clusters)
                
                filtered_clusters =[]
                for c in state.cluster_results:
                    new_paths = [p for p in c["paths"] if p in valid_paths]
                    if new_paths:
                        filtered_clusters.append({"ref": c, "name": c["name"], "paths": new_paths})

                GROUPS_PER_PAGE = int(state.groups_per_page)
                MAX_ITEMS_PER_GROUP = 30  # В свернутом виде
                ITEMS_PER_PAGE_CLUSTER = 60 # Во внутреннем развернутом виде (безопасно для DOM)
                # Адаптивный лимит свернутой ленты: 20 групп x 30 карточек = ~6000 элементов
                # DOM — event-loop и websocket этого не переживают. Больше групп на странице
                # -> компактнее лента (остальное по кнопке "Развернуть").
                COLLAPSED_CAP = MAX_ITEMS_PER_GROUP if GROUPS_PER_PAGE <= 8 else (20 if GROUPS_PER_PAGE <= 14 else 12)
                
                total_pages = max(1, (len(filtered_clusters) + GROUPS_PER_PAGE - 1) // GROUPS_PER_PAGE)
                if getattr(state, 'cluster_page', 1) > total_pages: state.cluster_page = 1
                
                async def change_page(d):
                    state.cluster_page = max(1, min(total_pages, getattr(state, 'cluster_page', 1) + d))
                    await _await_refreshable(cluster_gallery_ui.refresh())

                with ui.column().classes('w-full h-full flex flex-col p-0 m-0 gap-0 relative'):
                    with ui.column().classes('w-full shrink-0 bg-gray-900 p-4 pb-2 border-b border-gray-800 z-20 gap-0 shadow-md'):
                        with ui.row().classes('w-full flex justify-between items-center p-2 bg-gray-800 rounded-lg mb-2'):
                            with ui.row().classes('gap-2 items-center'):
                                ui.button('Выбрать всё', on_click=lambda: ui.timer(0, lambda: set_all('cluster', True), once=True)).props('outline color=white dense')
                                ui.button('Снять всё', on_click=lambda: ui.timer(0, lambda: set_all('cluster', False), once=True)).props('outline color=white dense')
                                ui.button(icon='filter_alt', on_click=lambda: (setattr(state, 'show_phys_filters_cluster', not getattr(state, 'show_phys_filters_cluster', False)), cluster_gallery_ui.refresh())).props('flat color=gray dense').tooltip('Доп. фильтры')
                            with ui.row().classes('gap-2 items-center'):
                                ui.button('Копировать по папкам ✔', icon='content_copy', on_click=lambda: _spawn(execute_cluster_action('copy'))).props('color=purple-800 text-white font-bold dense')
                                ui.button('Переместить по папкам ✔', icon='drive_file_move', on_click=lambda: _spawn(execute_cluster_action('move'))).props('color=purple-600 text-white font-bold dense')
                                ui.button('УДАЛИТЬ ✔', icon='delete_forever', on_click=lambda: _spawn(delete_items([p for p, c in state.sel_cluster.items() if c], 'cluster'))).props('color=red-10 text-white dense')
                        
                        if getattr(state, 'show_phys_filters_cluster', False):
                            with ui.row().classes('w-full bg-gray-800/50 p-2 rounded-lg mb-2 items-end gap-4 border border-gray-700'):
                                with ui.column().classes('gap-1 flex-1'):
                                    ui.label('Разрешение (Max сторона, px):').classes('text-xs text-gray-400')
                                    with ui.row().classes('w-full gap-2 flex-nowrap'):
                                        ui.number('Мин', value=0, format='%.0f').bind_value(state, 'filter_min_res').classes('flex-1')
                                        ui.number('Макс', value=10000, format='%.0f').bind_value(state, 'filter_max_res').classes('flex-1')
                                with ui.column().classes('gap-1 flex-1'):
                                    ui.label('Вес (МБ):').classes('text-xs text-gray-400')
                                    with ui.row().classes('w-full gap-2 flex-nowrap'):
                                        ui.number('Мин', value=0, format='%.1f').bind_value(state, 'filter_min_size').classes('flex-1')
                                        ui.number('Макс', value=10000, format='%.1f').bind_value(state, 'filter_max_size').classes('flex-1')
                                with ui.column().classes('gap-1 flex-1'):
                                    ui.label('Ориентация:').classes('text-xs text-gray-400')
                                    ui.select(['Любая', 'Горизонтальная', 'Вертикальная', 'Квадрат'], value='Любая').bind_value(state, 'filter_orientation').classes('w-full')
                                ui.button('Применить', on_click=cluster_gallery_ui.refresh).props('outline color=purple-800').classes('h-[40px]')

                        with ui.row().classes('w-full justify-center my-0 items-center gap-4'):
                            ui.button(icon='chevron_left', on_click=lambda: change_page(-1)).props('flat outline color=white')
                            ui.label(f'Страница {getattr(state, "cluster_page", 1)} из {total_pages}').classes('text-gray-300 font-bold')
                            ui.button(icon='chevron_right', on_click=lambda: change_page(1)).props('flat outline color=white')
                    
                    scroll_id = 'cluster_scroll_area'
                    with ui.column().classes('w-full flex-1 overflow-y-auto p-4 relative').props(f'id="{scroll_id}"'):
                        start_idx = (getattr(state, 'cluster_page', 1) - 1) * GROUPS_PER_PAGE
                        page_groups = filtered_clusters[start_idx : start_idx + GROUPS_PER_PAGE]
                        
                        if not page_groups:
                            ui.label("Нет файлов, подходящих под выбранный фильтр.").classes("text-gray-400 m-4")

                        # Fast strips must never outlive their DOM: cleared on every render
                        state.cluster_strips = {}
                        # пути групп ТЕКУЩЕЙ страницы: gid событий лент — индекс
                        # внутри страницы (см. dupes_page_groups)
                        state.cluster_page_groups = [g["paths"] for g in page_groups]

                        # ОДИН пакетный запрос метаданных на страницу (как на вкладке
                        # «Дубликаты»): разрешение и вес на карточке без SELECT-шторма.
                        _info_map = {}
                        try:
                            _page_paths = [p for _g in page_groups for p in _g["paths"]]
                            _c_info = search_engine.db_cache.conn.cursor()
                            for _i in range(0, len(_page_paths), 900):
                                _chunk = _page_paths[_i:_i+900]
                                _ph = ','.join(['?']*len(_chunk))
                                _c_info.execute(f"SELECT path, size_mb, width, height FROM files WHERE path IN ({_ph})", _chunk)
                                for _row in _c_info.fetchall():
                                    _info_map[_row[0]] = _row[1:]
                        except Exception:
                            pass

                        async def render_cluster_group(group_idx, group):
                            if state.fast_group_cards:
                                # === БЫСТРЫЙ РЕНДЕР (как на «Дубликатах»): шапка —
                                # нативные элементы, лента — один HTML-блок; по
                                # умолчанию РАЗВЕРНУТА (как на вкладке Дубли-
                                # каты): одна строка + чип «+ ещё N» только в
                                # свёрнутом виде; кнопка «Свернуть» в шапке
                                # складывает. Постраничности внутри групп нет.
                                fast_render_group_card('cluster', group_idx, group, _info_map,
                                                       collapsed_cap=COLLAPSED_CAP,
                                                       start_expanded=True)
                                return
                            paths = group["paths"]
                            is_expanded = {'val': False}
                            inner_page = {'val': 1}
                            
                            with ui.card().classes('w-full bg-gray-800 border border-gray-700 p-2 mb-4'):
                                with ui.row().classes('w-full justify-between items-center px-2 mb-2 flex-nowrap'):
                                    with ui.row().classes('gap-2 items-center flex-1 min-w-0'):
                                        ui.icon('folder', color='purple-400', size='sm')
                                        ui.input(value=group["name"], on_change=lambda e: group["ref"].update({"name": e.value})).classes('flex-1').props('dense borderless input-class="text-purple-400 font-bold text-lg"')
                                        ui.label(f"(Файлов: {len(paths)})").classes('font-bold text-purple-400 whitespace-nowrap')
                                    
                                    with ui.row().classes('gap-2 items-center shrink-0'):
                                        async def select_cluster(val):
                                            for p in paths: state.sel_cluster[p] = val
                                            await update_view()
                                        async def invert_cluster():
                                            for p in paths: state.sel_cluster[p] = not state.sel_cluster.get(p, False)
                                            await update_view()

                                        ui.button('Выделить', on_click=lambda: asyncio.create_task(select_cluster(True))).props('outline size=sm color=green')
                                        ui.button('Снять', on_click=lambda: asyncio.create_task(select_cluster(False))).props('outline size=sm color=red')
                                        ui.button('Инверт.', on_click=lambda: asyncio.create_task(invert_cluster())).props('outline size=sm color=blue').tooltip('Инвертировать выделение')
                                        
                                        btn_toggle = ui.button('Развернуть', on_click=lambda: asyncio.create_task(toggle_expand())).props('size=sm color=gray')
                                        if len(paths) <= COLLAPSED_CAP:
                                            btn_toggle.set_visibility(False)

                                content_container = ui.column().classes('w-full p-0 m-0')

                                async def toggle_expand():
                                    is_expanded['val'] = not is_expanded['val']
                                    inner_page['val'] = 1
                                    btn_toggle.text = 'Свернуть' if is_expanded['val'] else 'Развернуть'
                                    btn_toggle._props['color'] = 'purple' if is_expanded['val'] else 'gray'
                                    btn_toggle.update()
                                    await update_view()

                                async def update_view():
                                    content_container.clear()
                                    with content_container:
                                        start_i = 0
                                        if is_expanded['val']:
                                            start_i = (inner_page['val'] - 1) * ITEMS_PER_PAGE_CLUSTER
                                            end_i = start_i + ITEMS_PER_PAGE_CLUSTER
                                            visible_group = paths[start_i:end_i]
                                            row_cls = 'w-full gap-4 pb-2 items-start flex-wrap'
                                        else:
                                            visible_group = paths[:COLLAPSED_CAP]
                                            row_cls = 'w-full gap-4 pb-2 items-start overflow-x-auto flex-nowrap'
                                            
                                        hidden_count = 0 if is_expanded['val'] else len(paths) - COLLAPSED_CAP
                                        
                                        with ui.row().classes(row_cls):
                                            for _vi, path in enumerate(visible_group):
                                                safe_path = urllib.parse.quote(path)
                                                local_index = start_i + _vi
                                                
                                                with ui.column().classes('w-[200px] shrink-0 relative bg-gray-900 rounded overflow-hidden border border-gray-700 hover:border-purple-500 transition-colors'):
                                                    with ui.row().classes('absolute top-2 left-2 bg-black/60 rounded px-1 z-10'):
                                                        ui.checkbox().bind_value(state.sel_cluster, path).on('click', lambda e, i=local_index, p=path, pts=paths: _dupes_shift_click(e, i, p, 'cluster', pts),['shiftKey'])
                                                    
                                                    if path.lower().endswith(SUPPORTED_VIDEOS):
                                                        ui.label('▶ ВИДЕО').classes('absolute top-2 right-2 bg-blue-600/90 text-white text-[10px] font-bold px-1.5 py-0.5 rounded z-10 pointer-events-none shadow')

                                                    with ui.context_menu():
                                                        ui.menu_item('Скопировать путь', on_click=lambda p=path: ui.clipboard.write(p))
                                                        ui.menu_item('Открыть папку', on_click=lambda p=path: reveal_file_native(p))
                                                        ui.separator()
                                                        ui.menu_item('Удалить файл', on_click=lambda p=path: _spawn(delete_items([p], 'cluster'))).classes('text-red-400')

                                                    ui.image(f"/thumb/{safe_path}").classes('w-full h-[150px] object-contain cursor-pointer bg-black').props('fit=contain loading="lazy"').on('click', lambda e, idx=local_index, pts=paths: open_media(idx, pts))
                                                    
                                                    with ui.column().classes('p-2 gap-0 w-full'):
                                                        ui.label(os.path.basename(path)).classes('text-gray-400 text-[10px] truncate w-full').tooltip(path)

                                                # Отдаём цикл событий каждые 8 карточек: websocket не отстегивается
                                                if (_vi + 1) % 8 == 0:
                                                    await asyncio.sleep(0)

                                            if hidden_count > 0 and not is_expanded['val']:
                                                with ui.card().classes('w-[200px] h-[190px] shrink-0 flex flex-col items-center justify-center bg-gray-900 border border-dashed border-gray-600 gap-2 p-4 cursor-pointer hover:border-purple-500 transition-colors').on('click', toggle_expand):
                                                    ui.icon('more_horiz', size='3rem').classes('text-gray-500')
                                                    ui.label(f"+ еще {hidden_count} шт.").classes('text-center font-bold text-gray-300 text-lg')
                                                    ui.label("Нажмите, чтобы развернуть").classes('text-[10px] text-center text-purple-400')

                                        if is_expanded['val'] and len(paths) > ITEMS_PER_PAGE_CLUSTER:
                                            tot_c_pages = max(1, (len(paths) + ITEMS_PER_PAGE_CLUSTER - 1) // ITEMS_PER_PAGE_CLUSTER)
                                            
                                            async def change_c_page(d):
                                                inner_page['val'] = max(1, min(tot_c_pages, inner_page['val'] + d))
                                                await update_view()

                                            with ui.row().classes('w-full justify-center items-center gap-4 py-2 border-t border-gray-700 mt-4'):
                                                ui.button(icon='chevron_left', on_click=lambda: asyncio.create_task(change_c_page(-1))).props('flat outline color=purple size=sm')
                                                ui.label(f'Под-страница {inner_page["val"]} из {tot_c_pages}').classes('text-gray-400 text-xs font-bold')
                                                ui.button(icon='chevron_right', on_click=lambda: asyncio.create_task(change_c_page(1))).props('flat outline color=purple size=sm')

                                await update_view() # Первичная отрисовка

                        for group_idx, group in enumerate(page_groups):
                            await render_cluster_group(group_idx, group)
                            # Без паузы event-loop блокируется и websocket отстегивается
                            await asyncio.sleep(0)

                    ui.button(icon='keyboard_arrow_up', on_click=lambda: _fire_js(f'document.getElementById("{scroll_id}").scrollTo({{top: 0, behavior: "smooth"}})')).props('round color=purple-800').classes('absolute bottom-6 right-6 z-50 shadow-lg').tooltip('Наверх')
            
            with ui.column().classes('flex-1 w-0 bg-gray-900 rounded-xl border border-gray-800 overflow-hidden h-full relative p-0'):
                await cluster_gallery_ui()

    with ui.footer().classes('bg-gray-900 border-t border-gray-800 px-4 py-0 flex flex-row flex-nowrap items-center justify-between z-40 h-8 shadow-lg'):
        ui.label().bind_text_from(state, 'status_text').classes('text-blue-400 font-mono text-xs truncate max-w-[30%] shrink-0')
        ui.linear_progress(value=0, show_value=False).bind_value_from(state, 'progress').classes('flex-grow mx-4 h-1.5 rounded text-blue-600')
        
        ui.button('ПРЕРВАТЬ', icon='cancel', on_click=cancel_all_tasks) \
            .props('color=red size=sm dense outline') \
            .classes('shrink-0 py-0 min-h-0 text-xs font-bold mr-2 bg-red-900/20') \
            .bind_visibility_from(state, 'is_processing')
            
        ui.button('ЛОГИ', icon='terminal', on_click=log_drawer.toggle).props('flat text-color=white size=sm dense').classes('shrink-0 py-0 min-h-0 text-xs')

    ui.timer(0.5, update_ui_logs)

# ==========================================
# 5. REST API — доступ к возможностям приложения для внешних агентов
# ==========================================
# Базовый префикс: /api (Swagger UI: /docs, OpenAPI-схема: /openapi.json).
#
# Основные возможности (соответствуют вкладкам UI):
#   POST /api/dupes/find       — поиск дубликатов (вкладка «Дубликаты»)
#   GET  /api/dupes/results    — результаты последнего поиска дубликатов
#   POST /api/dupes/apply      — копировать/переместить/удалить дубликаты по группам
#   POST /api/cluster/build    — AI сортировка/кластеризация (вкладка «AI Сортировка»)
#   GET  /api/cluster/results  — результаты последней кластеризации
#   POST /api/cluster/apply    — копировать/переместить/удалить кластеры
#
#Обслуживающие эндпоинты:
#   GET  /api/health           — проверка живости
#   GET  /api/status           — состояние обработки, прогресс, активная задача
#   GET  /api/logs             — хвост лога
#   GET  /api/options          — допустимые значения параметров (режимы, модели и т.п.)
#   GET/POST /api/config       — чтение/слияние config.json
#   GET  /api/tasks            — список фоновых задач
#   GET  /api/tasks/{task_id}  — статус фоновой задачи
#   POST /api/tasks/cancel     — отмена активной задачи (или указанной по task_id)
#   GET  /api/files?dir=...    — список медиафайлов папки
#   GET  /media/<path>         — сам файл (существующий эндпоинт)
#   GET  /thumb/<path>         — миниатюра (существующий эндпоинт)
#
# Долгие операции (find/build/apply) выполняются в фоновом потоке и сразу
# отдают task_id; статус — GET /api/tasks/{id}, результат — соответствующий
# /results. В теле запроса можно передать wait=true — эндпоинт подождёт
# завершения (не дольше timeout) и вернёт результат сразу.
# ==========================================
from fastapi import HTTPException
from pydantic import BaseModel
from typing import Any, Optional

API_VERSION = '1.0'
api_start_lock = threading.Lock()   # сериализует «проверить занятость → создать задачу → запустить поток»


class _ApiTask:
    """Одна фоновая задача (поиск дубликатов / кластеризация / файловая операция)."""
    _seq = 0
    _seq_lock = threading.Lock()

    def __init__(self, kind: str, params: dict):
        with _ApiTask._seq_lock:
            _ApiTask._seq += 1
            n = _ApiTask._seq
        self.task_id = f'{kind}-{time.strftime("%Y%m%d-%H%M%S")}-{n:04d}'
        self.kind = kind
        self.params = params
        self.status = 'queued'          # queued|running|done|error|cancelled
        self.created_at = time.time()
        self.started_at = None
        self.finished_at = None
        self.progress = 0.0
        self.result = None              # JSON-совместимая полезная нагрузка
        self.error = None

    def as_dict(self, with_result=True):
        progress = self.progress
        extra = {}
        if self.status == 'running':
            # Движки пишут живой прогресс в глобальное состояние — отдаём его
            progress = state.progress
            extra['status_text'] = state.status_text
        d = {
            'task_id': self.task_id,
            'kind': self.kind,
            'status': self.status,
            'params': self.params,
            'progress': progress,
            'created_at': self.created_at,
            'started_at': self.started_at,
            'finished_at': self.finished_at,
            'error': self.error,
        }
        d.update(extra)
        if with_result:
            d['result'] = self.result
        return d


class _ApiTaskManager:
    """Реестр фоновых задач API. Движки приложения не рассчитаны на параллельный
    запуск, поэтому тяжёлая задача одна; хвост истории — на прерывание и отладку."""

    def __init__(self, keep=100):
        self._tasks = OrderedDict()
        self._keep = keep
        self._lock = threading.Lock()

    def create(self, kind, params):
        t = _ApiTask(kind, params)
        with self._lock:
            self._tasks[t.task_id] = t
            done = [k for k, v in self._tasks.items() if v.status not in ('queued', 'running')]
            for k in done[:max(0, len(done) - self._keep)]:
                self._tasks.pop(k, None)
        return t

    def get(self, task_id):
        return self._tasks.get(task_id)

    def active(self):
        for t in self._tasks.values():
            if t.status in ('queued', 'running'):
                return t
        return None

    def all(self):
        return list(self._tasks.values())


api_tasks = _ApiTaskManager()


def _api_check_busy():
    """Общий для всех тяжёлых эндпоинтов запрет параллельных запусков."""
    active = api_tasks.active()
    if active is not None:
        raise HTTPException(status_code=409, detail=(
            f'Уже выполняется задача {active.task_id} ({active.kind}). '
            'Дождитесь завершения или отмените: POST /api/tasks/cancel'))
    if state.is_processing:
        raise HTTPException(status_code=409, detail=(
            'Интерфейс уже обрабатывает данные (is_processing). '
            'Дождитесь завершения или нажмите ПРЕРВАТЬ в UI.'))


async def _api_wait_for_task(task, timeout):
    deadline = time.time() + max(1.0, float(timeout))
    while task.status in ('queued', 'running') and time.time() < deadline:
        await asyncio.sleep(0.2)
    return task.status not in ('queued', 'running')


def _api_dirs_to_str(dirs):
    """Список папок (или строка с переносами строк) -> строка для движков."""
    if isinstance(dirs, str):
        return '\n'.join(d.strip() for d in dirs.replace('\r', '\n').split('\n') if d.strip())
    if isinstance(dirs, (list, tuple)):
        return '\n'.join(str(d).strip() for d in dirs if str(d).strip())
    return ''


def _api_file_info(paths):
    """Пакетные метаданные файлов: таблица files БД + os.stat как фолбэк."""
    info = {}
    try:
        c = search_engine.db_cache.conn.cursor()
        for i in range(0, len(paths), 900):
            chunk = paths[i:i + 900]
            ph = ','.join(['?'] * len(chunk))
            c.execute(f'SELECT path, hash, size_mb, width, height, mtime FROM files WHERE path IN ({ph})', chunk)
            for row in c.fetchall():
                info[row[0]] = row[1:]
    except Exception:
        pass
    out = []
    for p in paths:
        meta = info.get(p)
        rec = {'path': p, 'name': os.path.basename(p)}
        if meta:
            rec['hash'], rec['size_mb'], rec['width'], rec['height'], rec['mtime'] = meta
        else:
            rec['hash'] = None
            rec['size_mb'] = None
            rec['width'] = None
            rec['height'] = None
            rec['mtime'] = None
        try:
            st = os.stat(p)
            rec['exists'] = True
            if rec['size_mb'] is None:
                rec['size_mb'] = round(st.st_size / 1048576, 3)
            if rec['mtime'] is None:
                rec['mtime'] = st.st_mtime
        except OSError:
            rec['exists'] = False
        out.append(rec)
    return out


def _api_serialize_groups(groups, page, per_page, max_files, full, item_key='groups'):
    """Постраничная сериализация групп/кластеров с метаданными файлов."""
    total_groups = len(groups)
    total_files = sum(len(g['paths']) for g in groups)
    start = max(0, (page - 1) * per_page)
    page_groups = groups[start:start + per_page]
    items = []
    for g in page_groups:
        paths = g['paths']
        shown = paths if full else paths[:max_files]
        items.append({
            'name': g['name'],
            'count': len(paths),
            'truncated': (not full) and len(paths) > len(shown),
            'files': _api_file_info(shown),
        })
    return {
        item_key: items,
        'total_groups': total_groups,
        'total_files': total_files,
        'page': page,
        'per_page': per_page,
        'pages': max(1, math.ceil(total_groups / per_page)),
    }


def _api_best_of_group(paths):
    """Лучший файл группы (макс. разрешение, затем размер) — тот же критерий,
    что и авто-выбора «худшие дубликаты» в UI."""
    info = {}
    try:
        c = search_engine.db_cache.conn.cursor()
        for i in range(0, len(paths), 900):
            chunk = paths[i:i + 900]
            ph = ','.join(['?'] * len(chunk))
            c.execute(f'SELECT path, size_mb, width, height FROM files WHERE path IN ({ph})', chunk)
            for row in c.fetchall():
                info[row[0]] = (row[2] or 0, row[3] or 0, row[4] or 0)
    except Exception:
        pass

    def score(p):
        size_mb, w, h = info.get(p, (0, 0, 0))
        return (w * h, size_mb, p)

    try:
        return max(paths, key=score)
    except ValueError:
        return paths[0]


def _api_refresh_gallery(kind):
    """Перерисовать галерею вкладки, если страница UI когда-либо открывалась."""
    try:
        ref = _dupes_gallery_ref if kind == 'dupes' else _cluster_gallery_ref
        if ref is not None:
            ref.refresh()
    except Exception:
        pass


def _api_bump_phys_memo():
    """Инвалидация мемо физической фильтрации галереи после перемещений/удалений."""
    memo = getattr(state, '_phys_filter_memo', None)
    if memo is not None:
        try:
            memo['ver'] += 1
        except Exception:
            pass


# ---------- Воркеры фоновых потоков ----------

def _api_dupes_worker(task, params, exts):
    state.is_processing = True
    search_engine.cancel_flag = False
    state.dupes_results = []
    state.sel_dupes.clear()
    task.status = 'running'
    task.started_at = time.time()
    try:
        state.add_log(f"[API] Запуск поиска дубликатов. Режим: {params['mode']}, папки: {params['dirs_count']}")
        if params['mode'] == 'exact':
            res = dupes_engine.find_exact(params['dirs'], exts)
        else:
            res = dupes_engine.find_similar(params['dirs'], exts, params['threshold'], params['video_frames'])
        groups = [{'name': f'Group_{i + 1:03d}', 'paths': g} for i, g in enumerate(res)]
        state.dupes_results = groups
        for g in groups:
            for p in g['paths']:
                state.sel_dupes[p] = False
        task.result = {
            'groups': len(groups),
            'files': sum(len(g['paths']) for g in groups),
            'results_url': '/api/dupes/results',
        }
        state.add_log(f"[API] ✅ Поиск дубликатов завершён: групп {len(groups)}, файлов {task.result['files']}")
    except Exception as e:
        task.error = f'{type(e).__name__}: {e}'
        state.add_log(f'[API] ❌ Ошибка поиска дубликатов: {e}')
    finally:
        state.is_processing = False
        state.progress = 1.0
        task.finished_at = time.time()
        if task.status != 'cancelled':
            task.status = 'error' if task.error else 'done'


def _api_cluster_worker(task, params, exts):
    state.is_processing = True
    search_engine.cancel_flag = False
    state.cluster_results = []
    state.sel_cluster.clear()
    task.status = 'running'
    task.started_at = time.time()
    try:
        state.add_log('[API] Начат процесс AI сортировки...')
        # Освобождаем VRAM от моделей других движков (как в UI-кнопке запуска)
        tag_engine.unload()
        aesthetic_engine.unload()
        nsfw_engine.unload()
        face_engine.unload()
        search_engine._unload_rerank_model()
        res = cluster_engine.build_clusters(
            params['dirs'], exts, params['algo'], params['k'], params['eps'],
            params['emb_model'], params['emb_size'], params['batch_size'],
            params['video_frames'], params['quant_mode'], params['align_domains'],
            params['eps_auto'])
        state.cluster_results = res
        for c in res:
            for p in c['paths']:
                state.sel_cluster[p] = False
        task.result = {
            'clusters': len(res),
            'files': sum(len(c['paths']) for c in res),
            'results_url': '/api/cluster/results',
        }
        state.add_log(f"[API] ✅ AI сортировка завершена: кластеров {len(res)}, файлов {task.result['files']}")
    except Exception as e:
        task.error = f'{type(e).__name__}: {e}'
        state.add_log(f'[API] ❌ Ошибка AI сортировки: {e}')
    finally:
        state.is_processing = False
        state.progress = 1.0
        task.finished_at = time.time()
        if task.status != 'cancelled':
            task.status = 'error' if task.error else 'done'


def _api_apply_worker(task, kind, action, dest, mode, explicit_paths, group_names):
    import ctypes
    com_initialized = False
    if os.name == 'nt':
        try:
            ctypes.windll.ole32.CoInitialize(None)
            com_initialized = True
        except Exception:
            pass
    state.is_processing = True
    task.status = 'running'
    task.started_at = time.time()
    try:
        results = state.dupes_results if kind == 'dupes' else state.cluster_results
        sel = state.sel_dupes if kind == 'dupes' else state.sel_cluster
        targets = []
        for gi, g in enumerate(results):
            if group_names and g['name'] not in group_names and str(gi) not in group_names:
                continue
            targets.append(g)
        plan = []
        for g in targets:
            paths = list(g['paths'])
            if mode == 'paths':
                chosen = [p for p in paths if p in explicit_paths]
            elif mode == 'all':
                chosen = paths
            else:  # auto: лучший файл (макс. разрешение/размер) оставляем, работаем с остальными
                best = _api_best_of_group(paths)
                chosen = [p for p in paths if p != best]
            for p in chosen:
                plan.append((g['name'], p))

        success = 0
        errors = []
        touched = set()
        for group_name, p in plan:
            try:
                if action == 'delete':
                    send2trash(os.path.normpath(p))
                    search_engine.db_cache.remove_paths([p])
                    touched.add(p)
                    success += 1
                    continue
                dest_folder = os.path.join(dest, group_name)
                os.makedirs(dest_folder, exist_ok=True)
                dst = os.path.join(dest_folder, os.path.basename(p))
                if os.path.abspath(p) == os.path.abspath(dst):
                    continue
                if action == 'copy':
                    shutil.copy2(p, dst)
                else:  # move
                    shutil.move(p, dst)
                    touched.add(p)
                success += 1
            except Exception as e:
                errors.append({'path': p, 'error': f'{type(e).__name__}: {e}'})

        # Обновление состояния — та же семантика, что у UI-кнопок вкладки
        if action != 'copy' and touched:
            new_groups = []
            for g in results:
                new_paths = [p for p in g['paths'] if p not in touched]
                if kind == 'dupes':
                    if len(new_paths) > 1:
                        new_groups.append({'name': g['name'], 'paths': new_paths})
                else:
                    if new_paths:
                        new_groups.append({'name': g['name'], 'paths': new_paths})
            if kind == 'dupes':
                state.dupes_results = new_groups
            else:
                state.cluster_results = new_groups
            for p in touched:
                sel.pop(p, None)
            _api_bump_phys_memo()

        state.add_log(f'[API] {kind}/{action}: успешно {success}, ошибок {len(errors)}, затронуто {len(touched)}')
        task.result = {
            'action': action,
            'planned': len(plan),
            'success': success,
            'errors': errors,
            'touched_paths': sorted(touched),
        }
    except Exception as e:
        task.error = f'{type(e).__name__}: {e}'
        state.add_log(f'[API] ❌ Ошибка применения операции ({kind}/{action}): {e}')
    finally:
        state.is_processing = False
        task.finished_at = time.time()
        if com_initialized:
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass
        if task.status != 'cancelled':
            task.status = 'error' if task.error else 'done'


# ---------- Модели запросов ----------

class DupesFindRequest(BaseModel):
    dirs: Any = None                    # список папок или строка с переносами строк
    mode: str = 'similar'               # exact | similar (pHash)
    threshold: int = 15                 # порог Хэмминга для similar (0-63)
    video_frames: str = '3 кадра (0%, 50%, 100%)'
    images: bool = True
    videos: bool = False
    wait: bool = False
    timeout: float = 900
    save_config: bool = False


class ClusterBuildRequest(BaseModel):
    dirs: Any = None
    algo: str = 'DBSCAN'                # DBSCAN | K-Means
    k: int = 40                         # число кластеров для K-Means
    eps: float = 0.4                    # DBSCAN eps (ручной)
    eps_auto: bool = True               # авто-подбор eps по k-distance
    emb_model: Optional[str] = None     # по умолчанию — из config.json
    emb_size: int = 512
    batch_size: int = 16
    video_frames: int = 4
    quant_mode: str = 'None'            # None | 8-bit | 4-bit
    align_domains: bool = True
    images: bool = True
    videos: bool = False
    wait: bool = False
    timeout: float = 1800
    save_config: bool = False


class ApplyRequest(BaseModel):
    action: str                         # copy | move | delete
    dest: Optional[str] = None          # обязателен для copy/move
    mode: str = 'auto'                  # auto (оставить лучший) | all | paths
    paths: Optional[list] = None        # для mode=paths
    groups: Optional[list] = None       # имена/индексы групп (по умолчанию — все)
    wait: bool = True
    timeout: float = 600


# ---------- Эндпоинты: дубликаты ----------

@app.post('/api/dupes/find')
async def api_dupes_find(req: DupesFindRequest):
    mode_raw = (req.mode or 'similar').strip().lower()
    if mode_raw in ('exact', 'hash', 'точный', 'точное'):
        mode = 'exact'
    elif mode_raw in ('similar', 'phash', 'похожие'):
        mode = 'similar'
    else:
        raise HTTPException(400, 'mode должен быть exact или similar')
    dirs_str = _api_dirs_to_str(req.dirs)
    if not dirs_str:
        raise HTTPException(400, 'dirs: укажите список папок или строку с переносами строк')
    missing = [d for d in dirs_str.split('\n') if not os.path.isdir(d)]
    if len(missing) == len(dirs_str.split('\n')):
        raise HTTPException(400, f'Ни одна папка не существует: {missing[:3]}')
    exts = []
    if req.images:
        exts.extend(SUPPORTED_IMAGES)
    if req.videos:
        exts.extend(SUPPORTED_VIDEOS)
    if not exts:
        raise HTTPException(400, 'Выберите хотя бы один тип файлов: images/videos')
    params = {
        'dirs': dirs_str,
        'mode': mode,
        'threshold': max(0, min(63, int(req.threshold))),
        'video_frames': req.video_frames,
        'images': req.images,
        'videos': req.videos,
        'dirs_count': len(dirs_str.split('\n')),
    }
    if req.save_config:
        save_config({
            'dupes_dir': dirs_str,
            'dupes_mode': 'Точные (Быстрый Хеш)' if mode == 'exact' else 'Похожие картинки и ВИДЕО (pHash)',
            'phash_threshold': params['threshold'],
            'dupes_video_frames': req.video_frames,
            'chk_img_dupes': req.images,
            'chk_vid_dupes': req.videos,
        })
    with api_start_lock:
        _api_check_busy()
        task = api_tasks.create('dupes-find', params)
        state.is_processing = True   # закрываем гонку до старта потока
        threading.Thread(target=_api_dupes_worker, args=(task, params, tuple(exts)),
                         daemon=True, name='api-dupes-find').start()
    if req.wait:
        await _api_wait_for_task(task, req.timeout)
        out = task.as_dict()
        if task.status == 'done':
            _api_refresh_gallery('dupes')
            out['results_page'] = _api_serialize_groups(state.dupes_results, 1, 20, 100, False, 'groups')
        return out
    return task.as_dict(with_result=False)


@app.get('/api/dupes/results')
def api_dupes_results(page: int = 1, per_page: int = 20, max_files: int = 500, full: bool = False):
    return _api_serialize_groups(
        state.dupes_results,
        max(1, page), max(1, min(per_page, 200)), max(1, min(max_files, 10000)), full, 'groups')


@app.post('/api/dupes/apply')
async def api_dupes_apply(req: ApplyRequest):
    return await _api_apply_run('dupes', req)


# ---------- Эндпоинты: AI сортировка (кластеризация) ----------

@app.post('/api/cluster/build')
async def api_cluster_build(req: ClusterBuildRequest):
    algo_raw = (req.algo or 'DBSCAN').strip().lower()
    if algo_raw in ('k-means', 'kmeans', 'кминс'):
        algo = 'K-Means'
    elif algo_raw in ('dbscan', 'дbscan'):
        algo = 'DBSCAN'
    else:
        raise HTTPException(400, 'algo должен быть DBSCAN или K-Means')
    quant = (req.quant_mode or 'None').strip()
    if quant not in ('None', '8-bit', '4-bit'):
        raise HTTPException(400, 'quant_mode должен быть None | 8-bit | 4-bit')
    emb_model = req.emb_model or load_config().get('cluster_emb_model') or 'Qwen/Qwen3-VL-Embedding-2B'
    dirs_str = _api_dirs_to_str(req.dirs)
    if not dirs_str:
        raise HTTPException(400, 'dirs: укажите список папок или строку с переносами строк')
    missing = [d for d in dirs_str.split('\n') if not os.path.isdir(d)]
    if len(missing) == len(dirs_str.split('\n')):
        raise HTTPException(400, f'Ни одна папка не существует: {missing[:3]}')
    exts = []
    if req.images:
        exts.extend(SUPPORTED_IMAGES)
    if req.videos:
        exts.extend(SUPPORTED_VIDEOS)
    if not exts:
        raise HTTPException(400, 'Выберите хотя бы один тип файлов: images/videos')
    params = {
        'dirs': dirs_str,
        'algo': algo,
        'k': max(1, int(req.k)),
        'eps': float(req.eps),
        'eps_auto': bool(req.eps_auto),
        'emb_model': emb_model,
        'emb_size': max(64, int(req.emb_size)),
        'batch_size': max(1, int(req.batch_size)),
        'video_frames': max(1, int(req.video_frames)),
        'quant_mode': quant,
        'align_domains': bool(req.align_domains),
        'dirs_count': len(dirs_str.split('\n')),
    }
    if req.save_config:
        save_config({
            'cluster_dir': dirs_str,
            'cluster_algo': algo,
            'cluster_k': params['k'],
            'cluster_eps': params['eps'],
            'cluster_eps_auto': params['eps_auto'],
            'chk_img_cluster': req.images,
            'chk_vid_cluster': req.videos,
            'cluster_emb_model': emb_model,
            'chk_align_domains': params['align_domains'],
        })
    with api_start_lock:
        _api_check_busy()
        task = api_tasks.create('cluster-build', params)
        state.is_processing = True   # закрываем гонку до старта потока
        threading.Thread(target=_api_cluster_worker, args=(task, params, tuple(exts)),
                         daemon=True, name='api-cluster-build').start()
    if req.wait:
        await _api_wait_for_task(task, req.timeout)
        out = task.as_dict()
        if task.status == 'done':
            _api_refresh_gallery('cluster')
            out['results_page'] = _api_serialize_groups(state.cluster_results, 1, 20, 100, False, 'clusters')
        return out
    return task.as_dict(with_result=False)


@app.get('/api/cluster/results')
def api_cluster_results(page: int = 1, per_page: int = 20, max_files: int = 500, full: bool = False):
    return _api_serialize_groups(
        state.cluster_results,
        max(1, page), max(1, min(per_page, 200)), max(1, min(max_files, 10000)), full, 'clusters')


@app.post('/api/cluster/apply')
async def api_cluster_apply(req: ApplyRequest):
    return await _api_apply_run('cluster', req)


# ---------- Общий apply (для обеих вкладок) ----------

async def _api_apply_run(kind, req: ApplyRequest):
    action = (req.action or '').strip().lower()
    if action not in ('copy', 'move', 'delete'):
        raise HTTPException(400, 'action должен быть copy | move | delete')
    mode = (req.mode or 'auto').strip().lower()
    if mode not in ('auto', 'all', 'paths'):
        raise HTTPException(400, 'mode должен быть auto | all | paths')
    if mode == 'paths' and not req.paths:
        raise HTTPException(400, 'mode=paths требует список paths')
    if action in ('copy', 'move') and not req.dest:
        raise HTTPException(400, 'dest обязателен для action=copy/move')
    if action in ('copy', 'move') and req.dest:
        try:
            os.makedirs(req.dest, exist_ok=True)
        except Exception as e:
            raise HTTPException(400, f'Не удалось создать dest {req.dest}: {e}')
    results = state.dupes_results if kind == 'dupes' else state.cluster_results
    if not results:
        raise HTTPException(409, f'Нет результатов ({kind}). Сначала выполните поиск/кластеризацию.')
    params = {
        'action': action,
        'dest': req.dest,
        'mode': mode,
        'groups': req.groups,
        'paths_count': len(req.paths) if req.paths else 0,
    }
    with api_start_lock:
        _api_check_busy()
        task = api_tasks.create(f'{kind}-apply', params)
        state.is_processing = True   # закрываем гонку до старта потока
        threading.Thread(target=_api_apply_worker,
                         args=(task, kind, action, req.dest, mode, set(req.paths or []), req.groups),
                         daemon=True, name='api-apply').start()
    if req.wait:
        await _api_wait_for_task(task, req.timeout)
        out = task.as_dict()
        if task.status == 'done':
            _api_refresh_gallery(kind)
            remaining = state.dupes_results if kind == 'dupes' else state.cluster_results
            out['remaining'] = {
                'groups': len(remaining),
                'files': sum(len(g['paths']) for g in remaining),
            }
        return out
    return task.as_dict(with_result=False)


# ---------- Обслуживающие эндпоинты ----------

@app.get('/api/health')
def api_health():
    return {'ok': True, 'app': 'MediaMind AI', 'api_version': API_VERSION, 'time': time.time()}


# Swagger UI и OpenAPI-схема: NiceGUI создаёт FastAPI с docs_url=None, поэтому
# регистрируем документации явно (иначе /docs и /openapi.json отдают 404/HTML).
@app.get('/api/openapi.json', include_in_schema=False)
def api_openapi_schema():
    from fastapi.openapi.utils import get_openapi
    routes = [r for r in app.routes if getattr(r, 'path', '').startswith('/api')]
    return get_openapi(title='MediaMind AI API', version=API_VERSION, routes=routes)


@app.get('/api/docs', include_in_schema=False)
def api_docs():
    from fastapi.openapi.docs import get_swagger_ui_html
    return get_swagger_ui_html(openapi_url='/api/openapi.json', title='MediaMind AI API')


@app.get('/api/status')
def api_status():
    active = api_tasks.active()
    return {
        'is_processing': state.is_processing,
        'progress': state.progress,
        'status_text': state.status_text,
        'active_task': active.as_dict(with_result=False) if active else None,
        'dupes': {
            'groups': len(state.dupes_results),
            'files': sum(len(g['paths']) for g in state.dupes_results),
        },
        'cluster': {
            'clusters': len(state.cluster_results),
            'files': sum(len(c['paths']) for c in state.cluster_results),
        },
        'server_time': time.time(),
    }


@app.get('/api/logs')
def api_logs(limit: int = 100):
    limit = max(1, min(limit, 5000))
    return {'lines': list(state.full_log_history)[-limit:]}


@app.get('/api/options')
def api_options():
    return {
        'dupes_modes': {
            'exact': 'Точные (Быстрый Хеш) — совпадение по контент-хешу',
            'similar': 'Похожие картинки и ВИДЕО (pHash) — по перцептивному хешу',
        },
        'video_frames_modes': [
            '1 кадр (Самое начало 0%)',
            '1 кадр (Середина 50%)',
            '3 кадра (0%, 50%, 100%)',
            '5 кадров (Равномерно)',
            '10 кадров (Равномерно)',
        ],
        'cluster_algos': ['DBSCAN', 'K-Means'],
        'embedding_models': ALL_EMBEDDING_MODELS,
        'quant_modes': ['None', '8-bit', '4-bit'],
        'image_exts': list(SUPPORTED_IMAGES),
        'video_exts': list(SUPPORTED_VIDEOS),
        'text_exts': list(SUPPORTED_TEXTS),
        'apply_actions': ['copy', 'move', 'delete'],
        'apply_modes': {
            'auto': 'оставить лучший файл группы (макс. разрешение/размер), остальное — в действие',
            'all': 'все файлы групп',
            'paths': 'только указанные пути',
        },
    }


@app.get('/api/config')
def api_config_get():
    return load_config()


@app.post('/api/config')
def api_config_set(updates: dict):
    if not isinstance(updates, dict):
        raise HTTPException(400, 'Тело запроса — JSON-объект с полями конфиг-а')
    save_config(updates)
    return {'ok': True, 'config': load_config()}


@app.get('/api/tasks')
def api_tasks_list():
    return {'tasks': [t.as_dict(with_result=False) for t in reversed(api_tasks.all())]}


@app.get('/api/tasks/{task_id}')
def api_task_get(task_id: str):
    t = api_tasks.get(task_id)
    if t is None:
        raise HTTPException(404, 'Задача не найдена')
    return t.as_dict()


@app.post('/api/tasks/cancel')
def api_tasks_cancel(body: Optional[dict] = None):
    task_id = (body or {}).get('task_id')
    if task_id:
        t = api_tasks.get(task_id)
        if t is None:
            raise HTTPException(404, 'Задача не найдена')
        if t.status not in ('queued', 'running'):
            return {'ok': True, 'task_id': task_id, 'status': t.status, 'note': 'Задача уже завершена'}
        search_engine.cancel()
        state.is_processing = False
        t.status = 'cancelled'
        t.finished_at = time.time()
        state.add_log(f'[API] 🛑 Задача отменена: {task_id}')
        return {'ok': True, 'task_id': task_id, 'status': 'cancelled'}
    active = api_tasks.active()
    if active is None:
        return {'ok': True, 'cancelled': None, 'note': 'Активных задач нет'}
    search_engine.cancel()
    state.is_processing = False
    active.status = 'cancelled'
    active.finished_at = time.time()
    state.add_log(f'[API] 🛑 Отменена активная задача: {active.task_id}')
    return {'ok': True, 'cancelled': active.task_id}


@app.get('/api/files')
def api_files(dir: str, type: str = 'all', limit: int = 5000):
    if not dir or not os.path.isdir(dir):
        raise HTTPException(400, f'Укажите существующую папку: ?dir=C:\\путь')
    t = (type or 'all').strip().lower()
    if t in ('image', 'images', 'img', 'картинк'):
        exts = SUPPORTED_IMAGES
    elif t in ('video', 'videos', 'видео', 'видео'):
        exts = SUPPORTED_VIDEOS
    elif t in ('text', 'txt', 'текст'):
        exts = SUPPORTED_TEXTS
    else:
        exts = SUPPORTED_IMAGES + SUPPORTED_VIDEOS + SUPPORTED_TEXTS
    files = search_engine.files_cache.list_files(dir)
    if files is None:
        files = []
        for root, _, fnames in os.walk(dir):
            for fn in fnames:
                files.append(os.path.join(root, fn))
    files = sorted(f for f in files if f.lower().endswith(exts))
    total = len(files)
    files = files[:max(1, min(limit, 100000))]
    return {'dir': dir, 'type': t, 'total': total, 'returned': len(files), 'files': files}


# ---------- Уникальные персонажи (лиц по кадрам) ----------
# Считает уникальных персонажей по папке с кадрами (напр., посекундная нарезка
# видео): детекция лиц (InsightFace buffalo_l) -> эмбеддинги -> кластеризация
# DBSCAN по косинусной дистанции. Один кластер = один персонаж; шум (метка -1)
# — разовые лица, в кластеры не попавшие.Representative-крапы кластеров
# сохраняются в crops_dir для визуальной проверки.

# ==========================================
# 5.1. Хелперы вкладки «Датасеты» — общие для UI и API
# ==========================================
def _chars_ffmpeg_path():
    p = state.chars_ffmpeg.strip()
    if p and os.path.isfile(p):
        return p
    w = shutil.which('ffmpeg')
    if w:
        return w
    for cand in (r'D:\Programs\Portable\yt-dlp\ffmpeg.exe', r'C:\ffmpeg\bin\ffmpeg.exe'):
        if os.path.isfile(cand):
            return cand
    return ''


def _chars_project_dirs(project):
    """Структура папки проекта: кадры, крапы, датасеты, клипы, кэш, маркер."""
    project = (project or '').strip().replace('\\', '/').rstrip('/')
    return {
        'root': project,
        'frames': os.path.join(project, 'frames'),
        'crops': os.path.join(project, 'crops'),
        'datasets': os.path.join(project, 'datasets'),
        'clips': os.path.join(project, 'clips'),
        'marker': os.path.join(project, '.project.json'),
        'cache_json': os.path.join(project, 'faces.json'),
        'cache_npz': os.path.join(project, 'faces.npz'),
    }


def _chars_video_fingerprint(video):
    st = os.stat(video)
    return f'{os.path.abspath(video)}|{st.st_size}|{int(st.st_mtime)}'


def _chars_marker_read(project):
    import json as _json
    try:
        with open(os.path.join(project, '.project.json'), encoding='utf-8') as fh:
            return _json.load(fh)
    except Exception:
        return None


def _chars_marker_write(project, video, extra=None):
    import json as _json
    d = {'video_path': os.path.abspath(video),
         'video_hash': _chars_video_fingerprint(video),
         'video_title': os.path.splitext(os.path.basename(video))[0],
         'updated_at': time.strftime('%Y-%m-%d %H:%M:%S')}
    if extra:
        d.update(extra)
    try:
        with open(os.path.join(project, '.project.json'), 'w', encoding='utf-8') as fh:
            _json.dump(d, fh, ensure_ascii=False, indent=1)
    except OSError as e:
        state.add_log(f'[Датасеты] ⚠ Не записан маркер проекта: {e}')


def _chars_clear_dir(path):
    """Удаляет содержимое папки (саму папку не трогает)."""
    if not path or not os.path.isdir(path):
        return 0
    n = 0
    for name in os.listdir(path):
        p = os.path.join(path, name)
        try:
            if os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
            else:
                os.remove(p)
                n += 1
        except OSError:
            pass
    return n


def _chars_cache_key(video, interval, stride, range_start='', range_end='', max_frames=0):
    return {'video_hash': _chars_video_fingerprint(video), 'interval': float(interval),
            'stride': int(stride), 'range_start': str(range_start or ''),
            'range_end': str(range_end or ''), 'max_frames': int(max_frames or 0)}


def _chars_cache_save(cache_dir, key, faces, face_nums):
    """Кэш детекции: faces.json (записи) + faces.npz (эмбеддинги float16).

    Хранит ВСЕ обнаруженные лица (фильтр det_thresh — при кластеризации),
    чтобы смена eps/det_thresh не сбрасывала кэш.
    """
    import json as _json
    try:
        meta = {'key': key, 'faces': [
            {'path': p, 'bbox': [float(v) for v in bb], 'score': float(s),
             'lm': lm, 'num': int(n),
             'front': (float(fr) if fr is not None else None)}
            for (p, bb, s, _e, lm, fr), n in zip(faces, face_nums)]}
        with open(os.path.join(cache_dir, 'faces.json'), 'w', encoding='utf-8') as fh:
            _json.dump(meta, fh, ensure_ascii=False)
        emb = np.array([f[3] for f in faces], dtype=np.float16)
        np.savez_compressed(os.path.join(cache_dir, 'faces.npz'), emb=emb)
    except Exception as e:
        state.add_log(f'[Датасеты] ⚠ Кэш детекции не сохранён: {e}')


def _chars_cache_try_load(cache_dir, key):
    """(faces, face_nums) по точному совпадению ключа кэша или None."""
    import json as _json
    try:
        with open(os.path.join(cache_dir, 'faces.json'), encoding='utf-8') as fh:
            meta = _json.load(fh)
        if meta.get('key') != key:
            return None
        emb = np.load(os.path.join(cache_dir, 'faces.npz'))['emb'].astype(np.float32)
        faces = [(f['path'], f['bbox'], f['score'], emb[i], f.get('lm'), f.get('front'))
                 for i, f in enumerate(meta['faces'])]
        nums = [f['num'] for f in meta['faces']]
        if len(faces) != int(emb.shape[0]):
            return None
        return faces, nums
    except Exception:
        return None


def _chars_frame_num(path):
    import re as _re
    m = _re.search(r'(\d+)', os.path.splitext(os.path.basename(path))[0])
    return int(m.group(1)) if m else None


def _chars_runs(frames, interval=1.0, offset=0.0, min_sec=0.5, gap_sec=2.0, pad_sec=0.3):
    """Группирует кадры в отрезки -> [(start_sec, dur_sec, [paths])].

    Кадр N отвечает секунде offset + (N-1)*interval. Промежутки между
    отрезками короче gap_sec склеиваются; отрезки короче min_sec
    отбрасываются; pad_sec добавляется до и после каждого отрезка.
    """
    pairs = sorted((n, f) for n, f in ((_chars_frame_num(f), f) for f in frames)
                   if n is not None)
    if not pairs:
        return []
    interval = max(0.01, float(interval))
    gap_frames = max(1, int(round(float(gap_sec) / interval)))
    runs = []
    for n, f in pairs:
        if runs and n - runs[-1][1] <= gap_frames:
            runs[-1][1] = n
            runs[-1][2].append(f)
        else:
            runs.append([n, n, [f]])
    out = []
    for a, b, fs in runs:
        start = float(offset) + (a - 1) * interval - float(pad_sec)
        end = float(offset) + (b - 1) * interval + interval + float(pad_sec)
        dur = end - start
        if dur < float(min_sec):
            continue
        out.append((max(0.0, start), dur, fs))
    return out


_chars_encoders = [
    ['-c:v', 'h264_nvenc', '-cq', '20', '-preset', 'p2'],
    ['-c:v', 'libx264', '-crf', '20', '-preset', 'veryfast'],
    ['-c:v', 'libopenh264'],
]
_chars_encoder_idx = [0]


def _chars_ffmpeg_cut(ff, video, start, dur, out):
    last_err = ''
    for i in range(_chars_encoder_idx[0], len(_chars_encoders)):
        enc = _chars_encoders[i]
        cmd = [ff, '-ss', str(start), '-i', video, '-t', str(dur)] + enc + \
              ['-c:a', 'aac', '-b:a', '128k', out, '-y', '-loglevel', 'error']
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            _chars_encoder_idx[0] = i
            return True, ''
        last_err = r.stderr.strip()
        if 'encoder' not in last_err.lower():
            return False, last_err
    return False, last_err or 'нет подходящего кодировщика'


def _chars_extract_frames(video, project, interval, range_start, range_end, ff, force=False):
    """Извлекает кадры из видео в <проект>/frames. Возвращает (count, skipped)."""
    dirs = _chars_project_dirs(project)
    frames_dir = dirs['frames']
    os.makedirs(frames_dir, exist_ok=True)
    existing = [f for f in os.listdir(frames_dir) if f.lower().endswith(SUPPORTED_IMAGES)]
    marker = _chars_marker_read(project)
    same_video = bool(marker) and marker.get('video_hash') == _chars_video_fingerprint(video)
    same_params = bool(marker) and marker.get('interval') == float(interval) and \
        str(marker.get('range_start', '')) == str(range_start or '') and \
        str(marker.get('range_end', '')) == str(range_end or '')
    if existing and same_video and same_params and not force:
        state.add_log(f'[Датасеты] Кадры уже извлечены ({len(existing)}) — этап пропущен')
        return len(existing), True
    if existing and not (same_video and same_params):
        state.add_log('[Датасеты] Видео/параметры изменились — очищаю frames/')
        _chars_clear_dir(frames_dir)
    fps = 1.0 / max(0.05, float(interval))
    cmd = [ff]
    if str(range_start or '').strip():
        cmd += ['-ss', str(float(range_start))]
    cmd += ['-i', video]
    if str(range_end or '').strip():
        cmd += ['-t', str(max(0.1, float(range_end) - float(range_start or 0)))]
    cmd += ['-vf', f'fps={fps}', '-q:v', '2', '-start_number', '1',
            os.path.join(frames_dir, 'frame_%04d.jpg'), '-y', '-loglevel', 'error']
    state.add_log(f'[Датасеты] Извлекаю кадры: интервал {interval}с -> {frames_dir}')
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise Exception(f'ffmpeg (кадры): {r.stderr.strip()[:300]}')
    files = [f for f in os.listdir(frames_dir) if f.lower().endswith(SUPPORTED_IMAGES)]
    state.add_log(f'[Датасеты] ✅ Кадры извлечены: {len(files)}')
    _chars_marker_write(project, video, extra={'interval': float(interval),
                                               'range_start': str(range_start or ''),
                                               'range_end': str(range_end or '')})
    return len(files), False


def _chars_datasets_worker(clusters, dest_root, sort_similarity=True):
    total = 0
    for c in clusters:
        sub = os.path.join(dest_root, f"character_{c['id']:02d}")
        os.makedirs(sub, exist_ok=True)
        if sort_similarity:
            # Первый файл — самое похожее лицо персонажу, далее по убыванию
            frames = c.get('best_first') or c['all_frames']
            for rank, fp in enumerate(frames, 1):
                shutil.copy2(fp, os.path.join(sub, f'{rank:04d}_{os.path.basename(fp)}'))
        else:
            frames = c['all_frames']
            for fp in frames:
                shutil.copy2(fp, os.path.join(sub, os.path.basename(fp)))
        total += len(frames)
        state.add_log(f"[Датасеты] Датасет character_{c['id']:02d}: {len(frames)} кадров -> {sub}")
    state.add_log(f'[Датасеты] ✅ Датасеты собраны: {len(clusters)} перс., {total} кадров -> {dest_root}')
    return total


def _chars_clips_worker(clusters, video, clips_root, ff, cfgd):
    """Нарезка клипов: таймкоды в именах, пропуск готовых частей (продолжение),
    3 части параллельно. Прерванный прогон continuing — готовые файлы не трогаются."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    made = [0]
    skipped = [0]
    lock = threading.Lock()
    max_end = 0.0
    char_runs = {}
    for c in clusters:
        label = f"character_{c['id']:02d}"
        runs = _chars_runs(c['all_frames'], cfgd['interval'],
                           float(cfgd.get('range_start') or 0),
                           cfgd['clip_min_sec'], cfgd['clip_gap_sec'], cfgd['clip_pad_sec'])
        if cfgd.get('clip_max') and len(runs) > int(cfgd['clip_max']):
            runs = sorted(runs, key=lambda r: -r[1])[:int(cfgd['clip_max'])]
            runs = sorted(runs, key=lambda r: r[0])
        char_runs[label] = runs
        for (start, dur, _fs) in runs:
            max_end = max(max_end, start + dur)
    width = max(4, len(str(int(max_end))))
    tasks = []
    for c in clusters:
        label = f"character_{c['id']:02d}"
        sub = os.path.join(clips_root, label)
        os.makedirs(sub, exist_ok=True)
        runs = char_runs[label]
        expected = set()
        for (start, dur, _fs) in runs:
            end = start + dur
            expected.add(f"t{int(start):0{width}d}-{int(round(end)):0{width}d}.mp4")
        # Удаляем устаревшие части: старое имя part*.mp4 и таймкоды прошлых параметров
        stale = [f for f in os.listdir(sub)
                 if f.lower().endswith('.mp4') and not f.endswith('_full.mp4')
                 and f not in expected]
        for f in stale:
            try:
                os.remove(os.path.join(sub, f))
            except OSError:
                pass
        if stale:
            state.add_log(f'[Датасеты] {label}: удалено устаревших частей: {len(stale)}')
        for (start, dur, _fs) in runs:
            end = start + dur
            name = f"t{int(start):0{width}d}-{int(round(end)):0{width}d}.mp4"
            tasks.append((label, sub, start, dur, os.path.join(sub, name), name))

    def cut_one(label, sub, start, dur, out, name):
        if search_engine.cancel_flag:
            return
        if os.path.exists(out) and os.path.getsize(out) > 0:
            with lock:
                skipped[0] += 1
            return
        state.status_text = f'Клипы: {label} [{start:.1f}..{start + dur:.1f}s]'
        ok, err = _chars_ffmpeg_cut(ff, video, round(start, 3), round(dur, 3), out)
        with lock:
            if ok:
                made[0] += 1
                state.add_log(f'[Датасеты] ✂ {label}/{name} [{start:.1f}..{start + dur:.1f}s]')
            else:
                state.add_log(f'[Датасеты] ❌ {label}/{name}: {err[:200]}')

    if tasks:
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(cut_one, *t) for t in tasks]
            for f in futs:
                f.result()
    if search_engine.cancel_flag:
        state.add_log('[Датасеты] Клипы: отменено пользователем — готовые части сохранены, следующий запуск продолжит')
    state.add_log(f'[Датасеты] ✅ Клипы: {made[0]} нарезано, {skipped[0]} пропущено (готовые) -> {clips_root}')
    return made[0]


def _chars_concat_worker(clusters, clips_root, ff):
    done = 0
    for c in clusters:
        label = f"character_{c['id']:02d}"
        sub = os.path.join(clips_root, label)
        if not os.path.isdir(sub):
            continue
        full = f'{label}_full.mp4'
        parts = sorted(f for f in os.listdir(sub)
                       if f.lower().endswith('.mp4') and f != full)
        if len(parts) < 2:
            continue
        listfile = os.path.join(sub, '_concat.txt')
        with open(listfile, 'w', encoding='utf-8') as fh:
            for p in parts:
                fh.write("file '" + os.path.join(sub, p).replace("'", "'\\''") + "'\n")
        out = os.path.join(sub, full)
        r = subprocess.run([ff, '-f', 'concat', '-safe', '0', '-i', listfile,
                            '-c', 'copy', out, '-y', '-loglevel', 'error'],
                           capture_output=True, text=True)
        try:
            os.remove(listfile)
        except OSError:
            pass
        if r.returncode == 0:
            done += 1
            state.add_log(f'[Датасеты] 🔗 Склеен {label}: {len(parts)} частей -> {out}')
        else:
            state.add_log(f'[Датасеты] ❌ Склейка {label}: {r.stderr.strip()[:200]}')
    state.add_log(f'[Датасеты] ✅ Склейка: {done} файл(ов)')
    return done


def _chars_resolve_frames(params):
    """(frames_dir, video, project) из параметров запроса; при необходимости извлекает кадры."""
    project = (params.get('project_dir') or '').strip()
    video = (params.get('video') or '').strip()
    frames_dir = (params.get('dir') or '').strip()
    if frames_dir and os.path.isdir(frames_dir):
        return frames_dir, video, project
    if not project:
        raise Exception('Укажите dir (папку с кадрами) или project_dir')
    os.makedirs(project, exist_ok=True)
    frames_dir = _chars_project_dirs(project)['frames']
    has_frames = os.path.isdir(frames_dir) and any(
        f.lower().endswith(SUPPORTED_IMAGES) for f in os.listdir(frames_dir))
    if not has_frames:
        if not video or not os.path.isfile(video):
            raise Exception('Кадров нет, видео не указано — выполните извлечение кадров')
        ff = _chars_ffmpeg_path()
        if not ff:
            raise Exception('ffmpeg не найден')
        _chars_extract_frames(video, project, params.get('interval', 1.0),
                              params.get('range_start'), params.get('range_end'),
                              ff, force=bool(params.get('force_frames')))
    return frames_dir, video, project


def _chars_select_clusters(clusters, params):
    """Выборка кластеров по select_ids / select_crops / select_frames / select_all."""
    want_ids = set(int(x) for x in (params.get('select_ids') or []))
    want_frames = set(int(x) for x in (params.get('select_frames') or []))
    for c in (params.get('select_crops') or []):
        fn = _crop_source_frame(c)
        if fn is not None:
            want_frames.add(fn)
    selected = []
    for c in clusters:
        crop_fn = _crop_source_frame(c['crop'])
        if params.get('select_all') or c['id'] in want_ids or \
           (crop_fn is not None and crop_fn in want_frames):
            selected.append(c)
    return selected


def _api_analyze_for_params(params, frames_dir, project, video):
    """_api_characters_analyze с настройками из параметров API-запроса."""
    stride = max(1, int(params.get('stride') or 1))
    cache_dir = project if params.get('use_cache', True) and project else None
    cache_key = _chars_cache_key(video, params.get('interval', 1.0), stride,
                                 params.get('range_start') or '', params.get('range_end') or '',
                                 params.get('max_frames') or 0) if video else None
    crops_dir = params.get('crops_dir')
    if not crops_dir:
        crops_dir = os.path.join(_chars_project_dirs(project)['crops']) if project else \
            (frames_dir.rstrip('\\/') + '_characters' if frames_dir else None)
    return _api_characters_analyze(
        frames_dir, float(params['eps']), max(1, int(params['min_samples'])),
        float(params['det_thresh']), int(params.get('max_frames') or 0), crops_dir,
        stride=stride, cache_dir=cache_dir, cache_key=cache_key,
        frame_offset=float(params.get('range_start') or 0),
        frame_interval=float(params.get('interval') or 1.0))


# Frontality threshold for the representative crop: frontality >= 0.5 corresponds
# to a yaw magnitude <= 30 deg (clear profiles fall below).
_CHARS_FRONTAL_THRESH = 0.5


def _chars_face_frontality(lm):
    """Frontality score 0..1 from the 5-point landmarks.

    Yaw estimate from the eye line and nose offset: the nose is projected onto
    the eye axis and its lateral drift (in eye-distance units) is converted to a
    yaw magnitude via asin. Score = 1 - yaw/60, so 1.0 is perfectly frontal and
    frontality >= 0.5 means yaw <= 30 deg. Returns None when landmarks are absent.
    """
    if lm is None or len(lm) < 10:
        return None
    le = np.array(lm[0:2], dtype=np.float64)
    rg = np.array(lm[2:4], dtype=np.float64)
    nose = np.array(lm[4:6], dtype=np.float64)
    eye_vec = rg - le
    eye_dist = float(np.linalg.norm(eye_vec)) + 1e-9
    eye_unit = eye_vec / eye_dist
    eye_mid = (le + rg) / 2
    lateral = abs(float(np.dot(nose - eye_mid, eye_unit))) / eye_dist
    lateral = min(1.0, lateral)
    yaw_deg = math.degrees(math.asin(lateral))
    return max(0.0, 1.0 - yaw_deg / 60.0)


def _chars_face_quality(img_cache, path, bbox, lm):
    """Качество лица-кандидата: (площадь, резкость, фронтальность 0..1).

    img_cache — словарь path->открытое CHG-изображение (кэш на весь прогон).
    Фронтальность — по 5 точкам landmark (глаза, нос, уголки рта):
    рассогласование носа между глаз (yaw), положение носа по вертикали
    (pitch), наклон линии глаз (roll).
    """
    area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
    sharp = 0.0
    front = 0.5
    img = img_cache.get(path)
    if img is None:
        try:
            img = Image.open(path).convert('L')
        except Exception:
            img = None
        img_cache[path] = img
    if img is not None:
        x1 = max(0, int(bbox[0])); y1 = max(0, int(bbox[1]))
        x2 = min(img.width, int(bbox[2])); y2 = min(img.height, int(bbox[3]))
        if x2 > x1 + 3 and y2 > y1 + 3:
            crop = img.crop((x1, y1, x2, y2))
            crop = crop.resize((max(8, crop.width * 128 // max(1, crop.height)), 128))
            arr = np.asarray(crop, dtype=np.float32)
            lap = (arr[1:-1, 1:-1] * 4 - arr[:-2, 1:-1] - arr[2:, 1:-1]
                   - arr[1:-1, :-2] - arr[1:-1, 2:])
            sharp = float(lap.var())
    if lm is not None and len(lm) >= 10:
        le = np.array(lm[0:2], dtype=np.float64)
        rg = np.array(lm[2:4], dtype=np.float64)
        nose = np.array(lm[4:6], dtype=np.float64)
        ml = np.array(lm[6:8], dtype=np.float64)
        mr = np.array(lm[8:10], dtype=np.float64)
        eye_vec = rg - le
        eye_dist = float(np.linalg.norm(eye_vec)) + 1e-9
        eye_mid = (le + rg) / 2
        nose_rel = (nose - eye_mid) / eye_dist
        mouth_mid = (ml + mr) / 2
        mouth_rel = (mouth_mid - eye_mid) / eye_dist
        yaw = abs(nose_rel[0])
        pitch_dev = abs(nose_rel[1] - 0.45)
        roll = abs(float(np.arctan2(eye_vec[1], eye_vec[0])))
        roll = min(roll, np.pi - roll)
        front = (max(0.0, 1 - yaw / 0.5) *
                 max(0.0, 1 - pitch_dev / 0.6) *
                 max(0.0, 1 - roll / 0.6))
    return area, sharp, front


def _api_characters_analyze(frames_dir, eps, min_samples, det_thresh, max_frames,
                            crops_dir, save_crops=True, stride=1, cache_dir=None,
                            cache_key=None, frame_offset=0.0, frame_interval=1.0):
    """Детекция лиц + кластеризация DBSCAN по папке с кадрами.

    Возвращает dict: files, faces, clusters[] (id, faces, frames, time_range_sec,
    first_frames, all_frames, crop), noise, crops_dir, cache_hit. Cada кластер —
    один персонаж; all_frames — полный список кадров, где встречалось его лицо.

    stride — детектировать каждый N-й кадр (остальные не анализируются);
    cache_dir/cache_key — кэш детекции (faces.json + faces.npz) в папке проекта;
    frame_offset/frame_interval — соответствие «номер кадра -> секунда» для
    диапазона обработки и интервала извлечения.
    """
    files = sorted(
        os.path.join(frames_dir, f) for f in os.listdir(frames_dir)
        if f.lower().endswith(SUPPORTED_IMAGES))
    if max_frames:
        files = files[:max_frames]
    if not files:
        raise Exception(f'В папке нет изображений: {frames_dir}')

    stride = max(1, int(stride))
    sample = files[::stride] if stride > 1 else files

    face_engine.load_model()
    faces = []       # (path, bbox, det_score, embedding, landmarks, frontality)
    face_nums = []   # номера кадров, параллельно faces
    cache_hit = False
    cached = _chars_cache_try_load(cache_dir, cache_key) if (cache_dir and cache_key) else None
    if cached is not None:
        cached_faces, cached_nums = cached
        if all(os.path.exists(p) for p, _bb, _s, _e, _lm, _fr in cached_faces):
            # Self-heal: the cache predates the frontal-first fix — entries lack
            # the per-face frontality field (or landmarks). Re-run detection once
            # over the same frames so frontal-first selection applies; complete
            # caches stay on the fast path (cache_hit, no re-detection).
            needs_front = any((f[5] is None) or (f[4] is None) for f in cached_faces)
            if needs_front:
                state.add_log(f'[Датасеты] Кэш детекции без фронтальности — пересчитываю детекцию ({len(sample)} кадров)...')
            else:
                faces = cached_faces
                face_nums = cached_nums
                cache_hit = True
    if not cache_hit:
        state.add_log(f'[Датасеты] Детекция лиц в {len(sample)} кадрах (шаг {stride})...')
        for i, p in enumerate(sample):
            if search_engine.cancel_flag:
                raise Exception('Инференс отменен пользователем.')
            try:
                img_bgr = face_engine._prep_image_bgr(p)
                if img_bgr is None:
                    continue
                # insightface 0.7.3: get() без det_thresh — сохраняем ВСЕ лица
                # (фильтр det_thresh — при кластеризации, чтобы кэш жил без него)
                for f in face_engine.app.get(img_bgr):
                    if float(f.det_score) >= 0.05:
                        # 5-point landmarks live in kps (the landmark attr is None)
                        lm = getattr(f, 'kps', None)
                        if lm is None:
                            lm = getattr(f, 'landmark', None)
                        lm_list = [float(v) for v in np.asarray(lm).reshape(-1)] if lm is not None else None
                        fr = _chars_face_frontality(lm_list)
                        faces.append((p, f.bbox, float(f.det_score), f.embedding, lm_list, fr))
                        face_nums.append(_chars_frame_num(p) or (i + 1))
            except Exception as e:
                state.add_log(f'[Датасеты] Кадр {os.path.basename(p)}: {e}')
            state.progress = (i + 1) / len(sample)
            state.status_text = f'Датасеты: кадры {i + 1}/{len(sample)}'
        if cache_dir and cache_key and faces:
            _chars_cache_save(cache_dir, cache_key, faces, face_nums)

    if not faces:
        raise Exception('Лица не найдены ни в одном кадре')
    # Фильтр по уверенности детекции — здесь, а не при детекции:
    # смена det_thresh не сбрасывает кэш детекции
    keep = [i for i, f in enumerate(faces) if f[2] >= det_thresh]
    if not keep:
        raise Exception(f'Ни одного лица с уверенностью >= {det_thresh}')
    faces = [faces[i] for i in keep]
    face_nums = [face_nums[i] for i in keep]

    X = np.array([f[3] for f in faces], dtype=np.float32)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    if not SKLEARN_AVAILABLE:
        raise Exception('Установите scikit-learn: pip install scikit-learn')
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric='cosine').fit_predict(X)
    face_clusters = [int(l) for l in labels]  # cluster label per face (auto-crop input)

    clusters = defaultdict(list)
    noise = 0
    for idx, lbl in enumerate(labels):
        if lbl == -1:
            noise += 1
        else:
            clusters[int(lbl)].append(idx)

    if crops_dir:
        os.makedirs(crops_dir, exist_ok=True)
    out_clusters = []
    ordered = sorted(clusters.items(), key=lambda kv: -len(kv[1]))
    img_cache = {}   # path -> CHG image (open-file cache for the whole run)
    for cid, members in ordered:
        # Predstavitel — luchshij obrazets: krupnoe + rezkoe + frontalnoe lico
        cand = sorted(members,
                      key=lambda j: -((faces[j][1][2] - faces[j][1][0]) *
                                      (faces[j][1][3] - faces[j][1][1])))[:50]
        quals = []
        for j in cand:
            area, sharp, front = _chars_face_quality(
                img_cache, faces[j][0], faces[j][1],
                faces[j][4] if len(faces[j]) > 4 else None)
            fr = faces[j][5] if len(faces[j]) > 5 else None  # frontality (cache field)
            quals.append((j, area, sharp, front, fr))
        areas = [q[1] for q in quals]
        sharps = [q[2] for q in quals]
        a_min, a_max = min(areas), max(areas)
        s_min, s_max = min(sharps), max(sharps)

        def _qscore(q):
            _j, area, sharp, front, _fr = q
            a_n = (area - a_min) / (a_max - a_min + 1e-9)
            s_n = (sharp - s_min) / (s_max - s_min + 1e-9)
            return 0.35 * a_n + 0.30 * s_n + 0.35 * front

        def _area_sharp(q):
            _j, area, sharp, _front, _fr = q
            a_n = (area - a_min) / (a_max - a_min + 1e-9)
            s_n = (sharp - s_min) / (s_max - s_min + 1e-9)
            return a_n + s_n

        # Frontal-first: prefer faces whose frontality clears the threshold
        # (yaw <= ~30 deg); among them pick by area + sharpness. Clusters with no
        # frontal face (or caches lacking the frontality field) fall back to the
        # combined area+sharpness+frontality score.
        frontal = [q for q in quals if q[4] is not None and q[4] >= _CHARS_FRONTAL_THRESH]
        best = max(frontal, key=_area_sharp)[0] if frontal else max(quals, key=_qscore)[0]
        path, bbox, score, _emb = faces[best][0], faces[best][1], faces[best][2], faces[best][3]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        crop_path = ''
        if save_crops and crops_dir:
            try:
                img = Image.open(path).convert('RGB').crop((max(0, x1), max(0, y1), x2, y2))
                crop_name = f'character_{len(out_clusters) + 1:02d}_from_{os.path.basename(path)}'
                img.save(os.path.join(crops_dir, crop_name + '.jpg'), quality=90)
                crop_path = os.path.join(crops_dir, crop_name + '.jpg')
            except Exception as e:
                state.add_log(f'[Датасеты] Крап кластера {cid}: {e}')
        frame_paths = sorted({faces[j][0] for j in members})
        secs = []
        for j in members:
            n = face_nums[j]
            if n:
                secs.append(round(frame_offset + (n - 1) * frame_interval, 1))
        # best_first — кадры кластера по убыванию сходства к центройду эмбеддингов
        emb_m = np.array([faces[j][3] for j in members], dtype=np.float32)
        if emb_m.ndim == 2 and len(emb_m):
            emb_n = emb_m / (np.linalg.norm(emb_m, axis=1, keepdims=True) + 1e-9)
            centroid = emb_n.mean(axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
            sims = emb_n @ centroid
            frame_sim = {}
            for j, s in zip(members, sims):
                p = faces[j][0]
                if float(s) > frame_sim.get(p, -2.0):
                    frame_sim[p] = float(s)
            best_first = sorted(frame_sim, key=lambda p: -frame_sim[p])
        else:
            best_first = list(frame_paths)
        out_clusters.append({
            'id': len(out_clusters) + 1,
            'label': cid,
            'faces': len(members),
            'frames': len(frame_paths),
            'time_range_sec': [min(secs), max(secs)] if secs else None,
            'first_frames': frame_paths[:10],
            'all_frames': frame_paths,
            'best_first': best_first,
            'crop': crop_path,
        })
    return {'files': files, 'faces': faces, 'clusters': out_clusters,
            'noise': noise, 'crops_dir': crops_dir, 'cache_hit': cache_hit,
            'face_clusters': face_clusters}


# ==========================================
# 5.1b. SAM 2.1 — автокроп персонажей точечными промптами
# ==========================================
# For every frame of a character's appearance SAM 2.1-tiny (ultralytics)
# segments the character with point prompts: positive point = center of that
# character's face bbox, negative point = center of the largest face bbox of a
# DIFFERENT cluster in the same frame (only when such a face exists). The crop
# is taken by MASK extent + pad_ratio padding, not by the detection box.
SAM_WEIGHTS_URL = 'https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_t.pt'
_sam_model = None
_sam_model_lock = threading.Lock()


def _sam_weights_path():
    """Path to sam2.1_t.pt under the app's weights/ dir; auto-download with resume."""
    wdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights')
    os.makedirs(wdir, exist_ok=True)
    path = os.path.join(wdir, 'sam2.1_t.pt')
    if os.path.isfile(path) and os.path.getsize(path) > 1024 * 1024:
        return path
    import urllib.request
    state.add_log(f'[Датасеты] SAM 2.1-tiny: скачиваю веса {SAM_WEIGHTS_URL}')
    tmp = path + '.part'
    try:
        start = os.path.getsize(tmp) if os.path.isfile(tmp) else 0
        req = urllib.request.Request(SAM_WEIGHTS_URL, headers={'User-Agent': 'MediaMindAI'})
        if start:
            req.add_header('Range', f'bytes={start}-')
        with urllib.request.urlopen(req, timeout=300) as resp, \
                open(tmp, 'ab' if (start and resp.status == 206) else 'wb') as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        shutil.move(tmp, path)
    except Exception as e:
        raise RuntimeError(f'Не удалось скачать sam2.1_t.pt: {e}') from e
    state.add_log(f'[Датасеты] SAM 2.1-tiny: веса скачаны -> {path}')
    return path


def _sam_load_model():
    """Load SAM 2.1-tiny once per process (module-level singleton)."""
    global _sam_model
    if _sam_model is not None:
        return _sam_model
    with _sam_model_lock:
        if _sam_model is None:
            try:
                from ultralytics import SAM
            except ImportError as e:
                raise RuntimeError(
                    'ultralytics не установлен — автокроп персонажей (SAM 2.1) требует: '
                    'pip install ultralytics') from e
            weights = _sam_weights_path()
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            state.add_log(f'[Датасеты] SAM 2.1-tiny: загрузка {os.path.basename(weights)} (device={device})')
            _sam_model = SAM(weights)
    return _sam_model


def _chars_crops_worker(selected, ana, crops_root, pad_ratio=0.05, transparent_bg=False):
    """Auto-crop selected characters with SAM 2.1 point prompts.

    For every frame of every selected character: positive point = center of the
    character's face bbox, negative point = center of the largest face bbox of a
    DIFFERENT cluster in the same frame (only when such a face exists). Crop by
    MASK extent + pad_ratio padding, clamped to frame bounds. Names carry rank
    prefixes 0001_frame_NNNN.png (order = descending similarity to the cluster
    centroid, same ranking as the dataset builder). Idempotent: existing files
    are never re-cut, a re-run finishes an interrupted pass.
    """
    faces = ana['faces']
    face_clusters = ana.get('face_clusters') or []
    by_frame = defaultdict(list)
    for i, f in enumerate(faces):
        cid = face_clusters[i] if i < len(face_clusters) else -1
        by_frame[f[0]].append((cid, f[1]))
    model = _sam_load_model()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pad_ratio = max(0.0, float(pad_ratio))
    made = 0
    skipped = 0
    datasets = []
    total_frames = sum(len(c.get('best_first') or c['all_frames']) for c in selected)
    done = 0
    for c in selected:
        label = f"character_{c['id']:02d}"
        lab = c.get('label', c['id'] - 1)  # DBSCAN label (0-based) of this cluster
        sub = os.path.join(crops_root, label)
        os.makedirs(sub, exist_ok=True)
        frames = c.get('best_first') or c['all_frames']
        files = []
        made_c = 0
        skip_c = 0
        for rank, fp in enumerate(frames, 1):
            done += 1
            state.progress = done / max(1, total_frames)
            state.status_text = f'Кроп: {label} кадр {rank}/{len(frames)}'
            if search_engine.cancel_flag:
                raise Exception('Инференс отменен пользователем.')
            entries = by_frame.get(fp) or []
            pos_bb = None
            neg_bb = None
            for cid, bb in entries:
                area = (bb[2] - bb[0]) * (bb[3] - bb[1])
                if cid == lab:
                    if pos_bb is None or area > (pos_bb[2] - pos_bb[0]) * (pos_bb[3] - pos_bb[1]):
                        pos_bb = bb
                elif cid >= 0 and cid != lab:
                    if neg_bb is None or area > (neg_bb[2] - neg_bb[0]) * (neg_bb[3] - neg_bb[1]):
                        neg_bb = bb
            if pos_bb is None:
                continue
            n = _chars_frame_num(fp) or rank
            name = f'{rank:04d}_frame_{n:04d}.png'
            out = os.path.join(sub, name)
            files.append(out)
            if os.path.isfile(out) and os.path.getsize(out) > 0:
                skipped += 1
                skip_c += 1
                continue
            arr = cv2.imread(fp, cv2.IMREAD_COLOR)
            if arr is None:
                state.add_log(f'[Датасеты] ❌ Кроп {label}/{name}: кадр не читается')
                continue
            H, W = arr.shape[:2]
            pts = [[(pos_bb[0] + pos_bb[2]) / 2.0, (pos_bb[1] + pos_bb[3]) / 2.0]]
            labels = [1]
            if neg_bb is not None:
                pts.append([(neg_bb[0] + neg_bb[2]) / 2.0, (neg_bb[1] + neg_bb[3]) / 2.0])
                labels.append(0)
            mask = None
            try:
                res = model.predict(arr, points=pts, labels=labels, device=device,
                                    retina_masks=True, verbose=False)
                if res:
                    m = res[0].masks
                    data = getattr(m, 'data', None)
                    if data is not None:
                        data = data.detach().cpu().numpy() if hasattr(data, 'detach') else np.asarray(data)
                        if data.ndim == 2:
                            data = data[None]
                        if data.shape[0] and data.shape[1:] != (H, W):
                            data = np.array([
                                cv2.resize(x.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                                for x in data])
                        if data.shape[0]:
                            px = int(pts[0][0]); py = int(pts[0][1])
                            chosen = None
                            for mi in range(data.shape[0]):
                                if data[mi][py, px]:
                                    chosen = data[mi]
                                    break
                            if chosen is None:
                                chosen = data[int(np.argmax(data.reshape(data.shape[0], -1).sum(axis=1)))]
                            if bool(chosen.any()):
                                mask = chosen
            except Exception as e:
                state.add_log(f'[Датасеты] ⚠ SAM {label}/{name}: {e}')
            if mask is not None:
                ys, xs = np.nonzero(mask)
                x1, x2 = int(xs.min()), int(xs.max())
                y1, y2 = int(ys.min()), int(ys.max())
            else:
                # No mask — fall back to the face bbox with the same padding
                x1, y1, x2, y2 = int(pos_bb[0]), int(pos_bb[1]), int(pos_bb[2]), int(pos_bb[3])
            bw = max(1, x2 - x1 + 1)
            bh = max(1, y2 - y1 + 1)
            pad = pad_ratio * max(bw, bh)
            X1 = int(max(0, round(x1 - pad)))
            Y1 = int(max(0, round(y1 - pad)))
            X2 = int(min(W, round(x2 + pad) + 1))
            Y2 = int(min(H, round(y2 + pad) + 1))
            crop_bgr = arr[Y1:Y2, X1:X2]
            if transparent_bg and mask is not None:
                rgba = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
                rgba[:, :, 3] = mask[Y1:Y2, X1:X2].astype(np.uint8) * 255
                cv2.imwrite(out, rgba)
            else:
                cv2.imwrite(out, crop_bgr)
            made += 1
            made_c += 1
        datasets.append({
            'label': label,
            'id': c['id'],
            'crop': c['crop'],
            'dest': sub,
            'frames': len(frames),
            'time_range_sec': c['time_range_sec'],
            'files': files,
            'made': made_c,
            'skipped': skip_c,
        })
        state.add_log(f'[Датасеты] Crops {label}: {made_c} cut, {skip_c} skipped (existing)')
    state.add_log(f'[Датасеты] ✅ Crops: {made} cut, {skipped} skipped (existing) -> {crops_root}')
    return datasets

def _crop_source_frame(crop_ref):
    """Номер исходного кадра из имени крапа вида character_04_from_frame_0147.jpg."""
    import re as _re
    if not crop_ref:
        return None
    m = _re.search(r'from_frame_(\d+)', os.path.basename(crop_ref.replace('\\', '/')))
    return int(m.group(1)) if m else None


class CharacterCountRequest(BaseModel):
    dir: Optional[str] = None           # папка с кадрами/картинками
    video: Optional[str] = None         # исходное видео (кадры извлекаются автоматически)
    project_dir: Optional[str] = None   # папка проекта (кадры/крапы/кэш внутри неё)
    interval: float = 1.0               # интервал извлечения кадров, сек
    range_start: Optional[float] = None # диапазон обработки, сек (None = с начала)
    range_end: Optional[float] = None   # диапазон обработки, сек (None = до конца)
    stride: int = 1                     # детектировать каждый N-й кадр
    use_cache: bool = True              # использовать кэш детекции лиц
    eps: float = 0.5                    # косинусная дистанция DBSCAN (порог «тот же человек»)
    min_samples: int = 2                # минимум лиц в кластере, чтобы считаться персонажем
    det_thresh: float = 0.7             # уверенность детекции лиц
    max_frames: int = 0                 # 0 = все кадры
    crops_dir: Optional[str] = None     # куда класть крапы-представители
    wait: bool = True
    timeout: float = 600


def _api_characters_worker(task, params):
    state.is_processing = True
    search_engine.cancel_flag = False
    task.status = 'running'
    task.started_at = time.time()
    try:
        frames_dir, video, project = _chars_resolve_frames(params)
        ana = _api_analyze_for_params(params, frames_dir, project, video)
        result = {
            'frames_processed': len(ana['files']),
            'faces_found': len(ana['faces']),
            'characters': len(ana['clusters']),
            'noise_faces': ana['noise'],
            'eps': params['eps'],
            'min_samples': params['min_samples'],
            'det_thresh': params['det_thresh'],
            'stride': params.get('stride', 1),
            'cache_used': bool(params.get('use_cache', True)) and bool(project),
            'cache_hit': ana['cache_hit'],
            'crops_dir': ana['crops_dir'],
            'clusters': ana['clusters'],
        }
        state.add_log(f"[API] ✅ Персонажей: {len(ana['clusters'])} "
                      f"(лиц всего {len(ana['faces'])}, шум {ana['noise']})")
        task.result = result
        global api_characters_last
        api_characters_last = {'dir': frames_dir, 'params': params, 'result': result,
                               'task_id': task.task_id, 'ts': time.time()}
    except Exception as e:
        task.error = f'{type(e).__name__}: {e}'
        state.add_log(f'[API] ❌ Ошибка подсчёта персонажей: {e}')
    finally:
        state.is_processing = False
        state.progress = 1.0
        task.finished_at = time.time()
        if task.status != 'cancelled':
            task.status = 'error' if task.error else 'done'


api_characters_last = None


@app.post('/api/characters/count')
async def api_characters_count(req: CharacterCountRequest):
    if not req.dir and not (req.video and req.project_dir):
        raise HTTPException(400, 'Укажите dir (папку с кадрами) или пару video + project_dir')
    params = {
        'dir': req.dir, 'video': req.video, 'project_dir': req.project_dir,
        'interval': float(req.interval),
        'range_start': req.range_start, 'range_end': req.range_end,
        'eps': float(req.eps),
        'min_samples': max(1, int(req.min_samples)),
        'det_thresh': float(req.det_thresh),
        'max_frames': int(req.max_frames),
        'crops_dir': req.crops_dir,
        'stride': max(1, int(req.stride)),
        'use_cache': bool(req.use_cache),
    }
    with api_start_lock:
        _api_check_busy()
        task = api_tasks.create('characters-count', params)
        state.is_processing = True   # закрываем гонку до старта потока
        threading.Thread(target=_api_characters_worker, args=(task, params),
                         daemon=True, name='api-characters').start()
    if req.wait:
        await _api_wait_for_task(task, req.timeout)
        out = task.as_dict()
        if task.status == 'done':
            out['characters_result'] = task.result
        return out
    return task.as_dict(with_result=False)


@app.get('/api/characters/results')
def api_characters_results():
    if api_characters_last is None:
        raise HTTPException(404, 'Подсчёт персонажей ещё не запускался')
    return api_characters_last


class CharacterDatasetRequest(BaseModel):
    dir: Optional[str] = None            # папка с кадрами
    video: Optional[str] = None          # исходное видео (кадры извлекаются автоматически)
    project_dir: Optional[str] = None    # папка проекта (кадры/крапы/кэш/datasets внутри)
    interval: float = 1.0
    range_start: Optional[float] = None
    range_end: Optional[float] = None
    eps: float = 0.7
    min_samples: int = 2
    det_thresh: float = 0.5
    stride: int = 1
    use_cache: bool = True
    max_frames: int = 0
    crops_dir: Optional[str] = None
    dest_root: Optional[str] = None      # куда создавать подпапки (по умолчанию проекта/datasets)
    select_ids: Optional[list] = None    # 1-based ID кластеров
    select_crops: Optional[list] = None  # крапы (имя/путь) — сопоставление по исходному кадру
    select_frames: Optional[list] = None # номера исходных кадров-представителей
    select_all: bool = False
    do_copy: bool = True                 # False = dry run (только показать, что копируется)
    sort_by_similarity: bool = True      # кадры датасета по убыванию сходства персонажу
    wait: bool = True
    timeout: float = 600


def _api_characters_dataset_worker(task, params):
    state.is_processing = True
    search_engine.cancel_flag = False
    task.status = 'running'
    task.started_at = time.time()
    try:
        frames_dir, video, project = _chars_resolve_frames(params)
        ana = _api_analyze_for_params(params, frames_dir, project, video)
        clusters = ana['clusters']
        selected = _chars_select_clusters(clusters, params)
        if not selected:
            raise Exception('Ни один кластер не выбран (проверь select_ids/select_crops/select_frames)')
        dest_root = params['dest_root'] or (
            _chars_project_dirs(project)['datasets'] if project else None)
        if not dest_root:
            raise Exception('Укажите dest_root или project_dir')
        os.makedirs(dest_root, exist_ok=True)
        sort_sim = bool(params.get('sort_by_similarity', True))
        datasets = []
        for c in selected:
            label = f"character_{c['id']:02d}"
            sub = os.path.join(dest_root, label)
            os.makedirs(sub, exist_ok=True)
            frames = (c.get('best_first') or c['all_frames']) if sort_sim else c['all_frames']
            copied = []
            for rank, fp in enumerate(frames, 1):
                name = f'{rank:04d}_{os.path.basename(fp)}' if sort_sim else os.path.basename(fp)
                dst = os.path.join(sub, name)
                if params['copy']:
                    shutil.copy2(fp, dst)
                copied.append(dst if params['copy'] else name)
            datasets.append({
                'label': label,
                'id': c['id'],
                'crop': c['crop'],
                'dest': sub,
                'frames': len(frames),
                'time_range_sec': c['time_range_sec'],
                'files': copied,
            })
        result = {
            'dest_root': dest_root,
            'copy': params['copy'],
            'eps': params['eps'],
            'total_characters': len(clusters),
            'datasets': datasets,
        }
        state.add_log(f"[API] ✅ Датасеты: {len(datasets)} персонажей -> {dest_root}")
        task.result = result
    except Exception as e:
        task.error = f'{type(e).__name__}: {e}'
        state.add_log(f'[API] ❌ Ошибка сборки датасетов: {e}')
    finally:
        state.is_processing = False
        state.progress = 1.0
        task.finished_at = time.time()
        if task.status != 'cancelled':
            task.status = 'error' if task.error else 'done'


@app.post('/api/characters/dataset')
async def api_characters_dataset(req: CharacterDatasetRequest):
    if not req.dir and not (req.project_dir or req.video):
        raise HTTPException(400, 'Укажите dir (папку с кадрами) или project_dir/video')
    if not (req.select_ids or req.select_crops or req.select_frames or req.select_all):
        raise HTTPException(400, 'Выберите персонажей: select_ids / select_crops / select_frames / select_all')
    params = {
        'dir': req.dir, 'video': req.video, 'project_dir': req.project_dir,
        'interval': float(req.interval), 'range_start': req.range_start, 'range_end': req.range_end,
        'eps': float(req.eps), 'min_samples': max(1, int(req.min_samples)),
        'det_thresh': float(req.det_thresh), 'max_frames': int(req.max_frames),
        'crops_dir': req.crops_dir, 'dest_root': req.dest_root,
        'stride': max(1, int(req.stride)), 'use_cache': bool(req.use_cache),
        'select_ids': req.select_ids, 'select_crops': req.select_crops,
        'select_frames': req.select_frames, 'select_all': req.select_all,
        'copy': req.do_copy,
        'sort_by_similarity': bool(req.sort_by_similarity),
    }
    with api_start_lock:
        _api_check_busy()
        task = api_tasks.create('characters-dataset', params)
        state.is_processing = True
        threading.Thread(target=_api_characters_dataset_worker, args=(task, params),
                         daemon=True, name='api-characters-dataset').start()
    if req.wait:
        await _api_wait_for_task(task, req.timeout)
        out = task.as_dict()
        if task.status == 'done':
            out['dataset_result'] = task.result
        return out
    return task.as_dict(with_result=False)


class ClipsCutRequest(BaseModel):
    video: Optional[str] = None          # исходное видео (для нарезки и извлечения кадров)
    project_dir: Optional[str] = None    # папка проекта (кадры/кэш/клипы внутри неё)
    dir: Optional[str] = None            # папка с кадрами (если без видео)
    clips_root: Optional[str] = None     # куда класть клипы (по умолчанию проекта/clips)
    interval: float = 1.0
    range_start: Optional[float] = None
    range_end: Optional[float] = None
    eps: float = 0.7
    min_samples: int = 2
    det_thresh: float = 0.5
    stride: int = 1
    use_cache: bool = True
    max_frames: int = 0
    crops_dir: Optional[str] = None
    select_ids: Optional[list] = None
    select_crops: Optional[list] = None
    select_frames: Optional[list] = None
    select_all: bool = False
    clip_min_sec: float = 0.5            # минимальная длина отрезка, сек
    clip_gap_sec: float = 2.0            # склеивать пропуски короче, сек
    clip_pad_sec: float = 0.3            # паддинг до/после отрезка, сек
    clip_max: int = 0                    # максимум клипов на персонажа (0 = без лимита)
    concat: bool = True                  # склеить части в <перс>_full.mp4
    wait: bool = True
    timeout: float = 1800


def _api_clips_cut_worker(task, params):
    state.is_processing = True
    search_engine.cancel_flag = False
    task.status = 'running'
    task.started_at = time.time()
    try:
        frames_dir, video, project = _chars_resolve_frames(params)
        if not video or not os.path.isfile(video):
            raise Exception('Для нарезки нужно video (исходное видео)')
        ana = _api_analyze_for_params(params, frames_dir, project, video)
        clusters = ana['clusters']
        selected = _chars_select_clusters(clusters, params)
        if not selected:
            raise Exception('Ни один кластер не выбран (проверь select_ids/select_crops/select_frames)')
        clips_root = params.get('clips_root') or (
            _chars_project_dirs(project)['clips'] if project else None)
        if not clips_root:
            raise Exception('Укажите clips_root или project_dir')
        os.makedirs(clips_root, exist_ok=True)
        ff = _chars_ffmpeg_path()
        if not ff:
            raise Exception('ffmpeg не найден')
        cfgd = {
            'interval': float(params.get('interval') or 1.0),
            'range_start': params.get('range_start') or '',
            'clip_min_sec': float(params.get('clip_min_sec', 0.5)),
            'clip_gap_sec': float(params.get('clip_gap_sec', 2.0)),
            'clip_pad_sec': float(params.get('clip_pad_sec', 0.3)),
            'clip_max': int(params.get('clip_max') or 0),
        }
        made = _chars_clips_worker(selected, video, clips_root, ff, cfgd)
        concatenated = 0
        if params.get('concat', True):
            concatenated = _chars_concat_worker(selected, clips_root, ff)
        per_char = []
        for c in selected:
            label = f"character_{c['id']:02d}"
            sub = os.path.join(clips_root, label)
            parts = sorted(f for f in os.listdir(sub)
                           if f.lower().endswith('.mp4') and not f.endswith('_full.mp4')) \
                if os.path.isdir(sub) else []
            full = os.path.join(sub, f'{label}_full.mp4')
            per_char.append({'id': c['id'], 'label': label, 'parts': len(parts),
                             'full': full if os.path.isfile(full) else None})
        result = {
            'clips_root': clips_root,
            'video': video,
            'clips_made': made,
            'concatenated': concatenated,
            'characters': per_char,
        }
        state.add_log(f"[API] ✅ Клипы: {made} файлов, склейка {concatenated} -> {clips_root}")
        task.result = result
    except Exception as e:
        task.error = f'{type(e).__name__}: {e}'
        state.add_log(f'[API] ❌ Ошибка нарезки клипов: {e}')
    finally:
        state.is_processing = False
        state.progress = 1.0
        task.finished_at = time.time()
        if task.status != 'cancelled':
            task.status = 'error' if task.error else 'done'


@app.post('/api/clips/cut')
async def api_clips_cut(req: ClipsCutRequest):
    if not req.project_dir and not req.dir:
        raise HTTPException(400, 'Укажите project_dir или dir')
    if not (req.select_ids or req.select_crops or req.select_frames or req.select_all):
        raise HTTPException(400, 'Выберите персонажей: select_ids / select_crops / select_frames / select_all')
    params = {
        'video': req.video, 'project_dir': req.project_dir, 'dir': req.dir,
        'clips_root': req.clips_root,
        'interval': float(req.interval), 'range_start': req.range_start, 'range_end': req.range_end,
        'eps': float(req.eps), 'min_samples': max(1, int(req.min_samples)),
        'det_thresh': float(req.det_thresh), 'max_frames': int(req.max_frames),
        'crops_dir': req.crops_dir,
        'stride': max(1, int(req.stride)), 'use_cache': bool(req.use_cache),
        'select_ids': req.select_ids, 'select_crops': req.select_crops,
        'select_frames': req.select_frames, 'select_all': req.select_all,
        'clip_min_sec': float(req.clip_min_sec), 'clip_gap_sec': float(req.clip_gap_sec),
        'clip_pad_sec': float(req.clip_pad_sec), 'clip_max': int(req.clip_max),
        'concat': bool(req.concat),
    }
    with api_start_lock:
        _api_check_busy()
        task = api_tasks.create('clips-cut', params)
        state.is_processing = True
        threading.Thread(target=_api_clips_cut_worker, args=(task, params),
                         daemon=True, name='api-clips-cut').start()
    if req.wait:
        await _api_wait_for_task(task, req.timeout)
        out = task.as_dict()
        if task.status == 'done':
            out['clips_result'] = task.result
        return out
    return task.as_dict(with_result=False)

class CropsCutRequest(BaseModel):
    video: Optional[str] = None          # исходное видео (кадры извлекаются автоматически)
    project_dir: Optional[str] = None    # папка проекта (кадры/крапы/кэш внутри неё)
    dir: Optional[str] = None            # папка с кадрами (если без видео)
    interval: float = 1.0
    range_start: Optional[float] = None
    range_end: Optional[float] = None
    stride: int = 1
    use_cache: bool = True
    eps: float = 0.5
    min_samples: int = 2
    det_thresh: float = 0.7
    max_frames: int = 0
    select_ids: Optional[list] = None
    select_crops: Optional[list] = None
    select_frames: Optional[list] = None
    select_all: bool = False
    pad_ratio: float = 0.05              # паддинг вокруг маски SAM (доля большей стороны)
    transparent_bg: bool = False         # PNG в RGBA: маска SAM как альфа-канал
    crops_dir: Optional[str] = None      # куда класть крапы (по умолчанию проекта/crops)
    wait: bool = True
    timeout: float = 1200


def _api_crops_cut_worker(task, params):
    global api_crops_last
    state.is_processing = True
    search_engine.cancel_flag = False
    task.status = 'running'
    task.started_at = time.time()
    try:
        frames_dir, video, project = _chars_resolve_frames(params)
        ana = _api_analyze_for_params(params, frames_dir, project, video)
        clusters = ana['clusters']
        selected = _chars_select_clusters(clusters, params)
        if not selected:
            raise Exception('Ни один кластер не выбран (проверь select_ids/select_crops/select_frames)')
        crops_root = params.get('crops_dir') or (
            _chars_project_dirs(project)['crops'] if project else None)
        if not crops_root:
            raise Exception('Укажите crops_dir или project_dir')
        os.makedirs(crops_root, exist_ok=True)
        datasets = _chars_crops_worker(selected, ana, crops_root,
                                      float(params.get('pad_ratio', 0.05)),
                                      bool(params.get('transparent_bg', False)))
        # Representative previews: ONLY for selected characters, written as
        # <crops_root>/character_NN_preview.png — the source crop (JPEG) is
        # re-encoded into a real PNG via PIL so Explorer can render it.
        # The double-extension character_NN_from_*.jpg.jpg files written into
        # the root by the analysis step are removed for every cluster, so the
        # root keeps nothing for unselected clusters.
        selected_ids = {c['id'] for c in selected}
        for c in clusters:
            src = c.get('crop') or ''
            if not src or not os.path.isfile(src):
                continue
            if c['id'] in selected_ids:
                prev = os.path.join(crops_root, f"character_{c['id']:02d}_preview.png")
                try:
                    with Image.open(src) as im:
                        im.save(prev, format='PNG')
                except Exception as e:
                    state.add_log(f'[Датасеты] ⚠ Preview re-encode {prev}: {e}')
                    shutil.copyfile(src, prev)
            try:
                os.remove(src)
            except OSError:
                pass
        for d in datasets:
            prev = os.path.join(crops_root, f"character_{d['id']:02d}_preview.png")
            if os.path.isfile(prev):
                d['crop'] = prev
        result = {'crops_root': crops_root, 'total_characters': len(clusters),
                  'datasets': datasets}
        state.crops_result = result
        state.add_log(f"[API] ✅ Crops: {sum(len(d['files']) for d in datasets)} crops -> {crops_root}")
        task.result = result
        api_crops_last = {'params': params, 'result': result,
                          'task_id': task.task_id, 'ts': time.time()}
    except Exception as e:
        task.error = f'{type(e).__name__}: {e}'
        state.add_log(f'[API] ❌ Ошибка автокропа персонажей: {e}')
    finally:
        state.is_processing = False
        state.progress = 1.0
        task.finished_at = time.time()
        if task.status != 'cancelled':
            task.status = 'error' if task.error else 'done'


api_crops_last = None


@app.post('/api/crops/cut')
async def api_crops_cut(req: CropsCutRequest):
    if not req.project_dir and not req.dir:
        raise HTTPException(400, 'Укажите project_dir или dir')
    if not (req.select_ids or req.select_crops or req.select_frames or req.select_all):
        raise HTTPException(400, 'Выберите персонажей: select_ids / select_crops / select_frames / select_all')
    params = {
        'video': req.video, 'project_dir': req.project_dir, 'dir': req.dir,
        'interval': float(req.interval), 'range_start': req.range_start, 'range_end': req.range_end,
        'eps': float(req.eps), 'min_samples': max(1, int(req.min_samples)),
        'det_thresh': float(req.det_thresh), 'max_frames': int(req.max_frames),
        'crops_dir': req.crops_dir,
        'stride': max(1, int(req.stride)), 'use_cache': bool(req.use_cache),
        'select_ids': req.select_ids, 'select_crops': req.select_crops,
        'select_frames': req.select_frames, 'select_all': req.select_all,
        'pad_ratio': float(req.pad_ratio), 'transparent_bg': bool(req.transparent_bg),
    }
    with api_start_lock:
        _api_check_busy()
        task = api_tasks.create('crops-cut', params)
        state.is_processing = True   # close the race before the thread starts
        threading.Thread(target=_api_crops_cut_worker, args=(task, params),
                         daemon=True, name='api-crops-cut').start()
    if req.wait:
        await _api_wait_for_task(task, req.timeout)
        out = task.as_dict()
        if task.status == 'done':
            out['crops_result'] = task.result
        return out
    return task.as_dict(with_result=False)


@app.get('/api/crops/results')
def api_crops_results():
    if api_crops_last is None:
        raise HTTPException(404, 'Автокроп персонажей ещё не запускался')
    return api_crops_last

class PipelineFramesRequest(BaseModel):
    video: str                           # исходное видео
    project_dir: str                     # папка проекта (кадры в неё/frames)
    interval: float = 1.0                # интервал извлечения кадров, сек
    range_start: Optional[float] = None  # диапазон обработки, сек (None = с начала)
    range_end: Optional[float] = None    # диапазон обработки, сек (None = до конца)
    force: bool = False                  # переподнять, даже если кадры уже есть
    wait: bool = True
    timeout: float = 900


def _api_pipeline_frames_worker(task, params):
    state.is_processing = True
    search_engine.cancel_flag = False
    task.status = 'running'
    task.started_at = time.time()
    try:
        project = params['project_dir']
        os.makedirs(project, exist_ok=True)
        ff = _chars_ffmpeg_path()
        if not ff:
            raise Exception('ffmpeg не найден')
        count, skipped = _chars_extract_frames(params['video'], project, params['interval'],
                                               params['range_start'], params['range_end'],
                                               ff, force=params['force'])
        result = {'frames_dir': _chars_project_dirs(project)['frames'],
                  'count': count, 'skipped': skipped}
        state.add_log(f"[API] ✅ Кадры: {count} (пропуск: {skipped})")
        task.result = result
    except Exception as e:
        task.error = f'{type(e).__name__}: {e}'
        state.add_log(f'[API] ❌ Ошибка извлечения кадров: {e}')
    finally:
        state.is_processing = False
        state.progress = 1.0
        task.finished_at = time.time()
        if task.status != 'cancelled':
            task.status = 'error' if task.error else 'done'


@app.post('/api/pipeline/frames')
async def api_pipeline_frames(req: PipelineFramesRequest):
    if not req.video or not os.path.isfile(req.video):
        raise HTTPException(400, 'video: файл не найден')
    if not req.project_dir:
        raise HTTPException(400, 'project_dir: укажите папку проекта')
    params = {
        'video': req.video, 'project_dir': req.project_dir,
        'interval': float(req.interval),
        'range_start': req.range_start, 'range_end': req.range_end,
        'force': bool(req.force),
    }
    with api_start_lock:
        _api_check_busy()
        task = api_tasks.create('pipeline-frames', params)
        state.is_processing = True
        threading.Thread(target=_api_pipeline_frames_worker, args=(task, params),
                         daemon=True, name='api-pipeline-frames').start()
    if req.wait:
        await _api_wait_for_task(task, req.timeout)
        out = task.as_dict()
        if task.status == 'done':
            out['frames_result'] = task.result
        return out
    return task.as_dict(with_result=False)


class FaceSearchRequest(BaseModel):
    ref_img: str                        # фото с лицом (референс/шаблон)
    dirs: list                         # папки для поиска
    threshold: float = 0.40            # мин. сходство косинусного косинуса (как во вкладке «Поиск по лицу»)
    images: bool = True
    videos: bool = False               # видео — по первому кадру
    batch_size: int = 16
    wait: bool = True
    timeout: float = 900


def _api_face_search_worker(task, params):
    state.is_processing = True
    search_engine.cancel_flag = False
    task.status = 'running'
    task.started_at = time.time()
    try:
        exts = []
        if params['images']:
            exts.extend(SUPPORTED_IMAGES)
        if params['videos']:
            exts.extend(SUPPORTED_VIDEOS)
        face_engine.batch_size = params['batch_size']
        state.add_log(f"[API] Поиск по лицу: ref={os.path.basename(params['ref_img'])}, "
                      f"папок={len(params['dirs'])}, порог={params['threshold']}")
        # Как во вкладке «Поиск по лицу»: освобождаем VRAM от других движков
        search_engine._unload_embedding_model()
        aesthetic_engine.unload()
        nsfw_engine.unload()
        tag_engine.unload()

        results = []
        for d in params['dirs']:
            results.extend(face_engine.search_faces(params['ref_img'], d, tuple(exts), params['threshold']))
        results.sort(key=lambda x: x[0], reverse=True)
        result = {
            'ref_img': params['ref_img'],
            'dirs': params['dirs'],
            'threshold': params['threshold'],
            'matches': len(results),
            'results': [{'similarity': round(float(s), 4), 'path': p} for s, p in results],
        }
        state.add_log(f'[API] ✅ Поиск по лицу: совпадений {len(results)}')
        task.result = result
        global api_face_last
        api_face_last = {'params': params, 'result': result,
                         'task_id': task.task_id, 'ts': time.time()}
    except Exception as e:
        task.error = f'{type(e).__name__}: {e}'
        state.add_log(f'[API] ❌ Ошибка поиска по лицу: {e}')
    finally:
        state.is_processing = False
        state.progress = 1.0
        task.finished_at = time.time()
        if task.status != 'cancelled':
            task.status = 'error' if task.error else 'done'


api_face_last = None


@app.post('/api/face/search')
async def api_face_search(req: FaceSearchRequest):
    if not req.ref_img or not os.path.isfile(req.ref_img):
        raise HTTPException(400, 'ref_img: файл не найден')
    dirs = [d for d in (req.dirs or []) if d and os.path.isdir(d)]
    if not dirs:
        raise HTTPException(400, 'dirs: укажите хотя бы одну существующую папку')
    if not (req.images or req.videos):
        raise HTTPException(400, 'Включите хотя бы один из флагов images/videos')
    params = {
        'ref_img': req.ref_img, 'dirs': dirs, 'threshold': float(req.threshold),
        'images': req.images, 'videos': req.videos, 'batch_size': max(1, int(req.batch_size)),
    }
    with api_start_lock:
        _api_check_busy()
        task = api_tasks.create('face-search', params)
        state.is_processing = True
        threading.Thread(target=_api_face_search_worker, args=(task, params),
                         daemon=True, name='api-face-search').start()
    if req.wait:
        await _api_wait_for_task(task, req.timeout)
        out = task.as_dict()
        if task.status == 'done':
            out['face_result'] = task.result
        return out
    return task.as_dict(with_result=False)


@app.get('/api/face/results')
def api_face_results():
    if api_face_last is None:
        raise HTTPException(404, 'Поиск по лицу ещё не запускался')
    return api_face_last


if __name__ in {"__main__", "__mp_main__"}:
    parser = argparse.ArgumentParser(description="AI Media Organizer Pro")
    parser.add_argument('--server-only', action='store_true', help='Запустить в режиме сервера (без локального окна)')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='IP адрес для сервера')
    parser.add_argument('--port', type=int, default=8190, help='Порт сервера')
    
    args, unknown = parser.parse_known_args()

    # SageAttention включается ТОЛЬКО если явно включен в настройках вкладки поиска:
    # это приближённое внимание и оно немного меняет векторы эмбеддингов (по умолчанию выкл).
    if load_config().get('sage_attention'):
        apply_sage_attention()

    if args.server_only:
        print(f"🌐 Режим сервера активирован. Откройте в браузере: http://{args.host}:{args.port}")
        # native=False отключает десктопное окно, show=False предотвращает автоматическое открытие вкладки
        ui.run(title="AI Media Organizer Pro", host=args.host, port=args.port, native=False, show=False, dark=True, reload=False, reconnect_timeout=30.0)
    else:
        # Стандартный оконный (Native) режим
        ui.run(title="AI Media Organizer Pro", port=args.port, native=True, dark=True, window_size=(1400, 900), reload=False, reconnect_timeout=30.0)
