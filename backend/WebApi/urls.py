import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from uuid import uuid4

from django.http import HttpResponse, JsonResponse
from django.urls import path
from django.views.decorators.http import require_GET, require_http_methods

from BusinessLogicLayer.ensemble import TRAINING_MODEL_COUNT
from BusinessLogicLayer.ensemble_executor import EnsembleExecutor
from DataAccessLayer.data_parser import (
    DATE_COLUMN,
    DEFAULT_DATASET_PATH,
    HISTORY_COLUMNS,
    SERIES_COLUMNS,
    WEEK,
    DataParser,
)


# Константы конфигурации приложения и переменные, хранящие объекты работы приложения.
DATASETS_DIR = Path(DEFAULT_DATASET_PATH).parent
DATASET_ERRORS = (ValueError, TypeError, OverflowError)
_lock = Lock()
_jobs = {}
_running_job = None
_active_model = None
_executor = None


# Возвращает сводку по датасетам, сведения об активной модели и последней задаче обучения.
@require_GET
def list_datasets(request):
    with _lock:
        datasets = []
        for file in _dataset_files():
            entry = _dataset_entry(file)
            try:
                entry["summary"] = _read_dataset_details(file)["summary"]
            except DATASET_ERRORS as error:
                entry.update(summary=None, error=str(error))
            datasets.append(entry)

        return JsonResponse({
            "datasets": datasets,
            "active_model": _active_model,
            "latest_job": _jobs[next(reversed(_jobs))] if _jobs else None,
        })


# Проверяет загруженный CSV во временном файле и сохраняет его под новым идентификатором.
@require_http_methods(["POST"])
def save_dataset(request):
    with _lock:
        upload = request.FILES.get("file")
        if upload is None:
            return _error("Передайте CSV в поле file формы multipart/form-data.", 400)

        dataset_id = uuid4().hex
        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        file = DATASETS_DIR / f"{dataset_id}.csv"
        metadata = _metadata_path(file)

        with NamedTemporaryFile(dir=DATASETS_DIR, suffix=".upload", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                for chunk in upload.chunks():
                    stream.write(chunk)
                stream.close()
                details = _dataset_details(temporary)
                metadata.write_text(json.dumps({"name": upload.name}, ensure_ascii=False), encoding="utf-8")
                temporary.replace(file)
            except DATASET_ERRORS as error:
                return _error(error, 400)
            finally:
                stream.close()
                temporary.unlink(missing_ok=True)
                if not file.exists():
                    metadata.unlink(missing_ok=True)

        return JsonResponse({**_dataset_entry(file), **details}, status=201)


# Возвращает сведения о выбранном датасете или удаляет его в зависимости от метода запроса.
@require_http_methods(["GET", "DELETE"])
def dataset_detail(request, dataset_id):
    with _lock:
        file = _find_dataset(dataset_id)
        if file is None:
            return _error("Версия датасета не найдена.", 404)
        if request.method == "DELETE":
            return _delete_datasets([file])
        try:
            return JsonResponse({**_dataset_entry(file), **_read_dataset_details(file)})
        except DATASET_ERRORS as error:
            return _error(error, 400)


# Удаляет все датасеты, если обучение сейчас не выполняется.
@require_http_methods(["DELETE"])
def delete_dataset(request):
    with _lock:
        return _delete_datasets(_dataset_files())


# Возвращает сводку по самому свежему CSV и идентификатор датасета активной модели.
@require_GET
def get_current_dataset(request):
    with _lock:
        latest = next(iter(_dataset_files()), None)
        if latest is None:
            return _error("Датасет ещё не загружен.", 404)
        try:
            summary = _read_dataset_details(latest)["summary"]
        except DATASET_ERRORS as error:
            return _error(error, 400)
        return JsonResponse({
            "dataset_id": latest.stem,
            "summary": summary,
            "active_model_dataset_id": _active_model["dataset_id"] if _active_model else None,
        })


# Проверяет выбранные серии, создает задачу и запускает обучение в отдельном потоке.
@require_http_methods(["POST"])
def train(request):
    global _running_job

    try:
        payload = _json(request)
        dataset_id = payload.get("dataset_id")

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("Укажите поле dataset_id.")

        region = _optional_filter(payload, "region")
        product_type = _optional_filter(payload, "product_type")
    except ValueError as error:
        return _error(error, 400)

    with _lock:
        if _running_job is not None:
            return _error("Обучение уже выполняется.", 409)
        dataset = _find_dataset(dataset_id)
        if dataset is None:
            return _error("Версия датасета не найдена.", 404)
        try:
            series = _read_dataset_details(dataset)["series"]
        except DATASET_ERRORS as error:
            return _error(error, 400)
        if not any(
            pair["can_train"]
            and (region is None or pair["region"] == region)
            and (product_type is None or pair["product_type"] == product_type)
            for pair in series
        ):
            return _error("Для выбранных параметров нужна серия хотя бы из двух недель подряд.", 400)

        job_id = uuid4().hex
        job = {
            "id": job_id,
            "dataset_id": dataset_id,
            "region": region,
            "product_type": product_type,
            "status": "running",
            "error": None,
            "completed_models": 0,
            "total_models": TRAINING_MODEL_COUNT,
        }
        _jobs[job_id] = job
        _running_job = job_id
        try:
            Thread(target=_train, args=(job_id, dataset, region, product_type), daemon=True).start()
        except RuntimeError as error:
            job.update(status="failed", error=str(error))
            _running_job = None
            return JsonResponse(job, status=503)
        return JsonResponse(job, status=202)


# Возвращает состояние задачи по ее идентификатору и число готовых моделей.
@require_GET
def get_training_status(request, job_id):
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return _error("Задача обучения не найдена.", 404)
        return JsonResponse(job)


# Передает активной модели регион и тип товара и возвращает прогноз по этой паре.
@require_GET
def get_predictions(request):
    region = request.GET.get("region", "").strip()
    product_type = request.GET.get("product_type", "").strip()

    if not region or not product_type:
        return _error("Укажите параметры region и product_type в URL.", 400)

    with _lock:
        if _running_job is not None:
            return _error("Дождитесь завершения обучения.", 409)
        if _executor is None:
            return _error("Сначала обучите модель.", 409)
        try:
            prediction = _executor.execute(region, product_type)
        except ValueError as error:
            return _error(error, 400)
        return JsonResponse({"dataset_id": _active_model["dataset_id"], **prediction})


def _error(message, status):
    return JsonResponse({"error": str(message)}, status=status)


# Читает тело запроса и проверяет, что оно содержит объект JSON.
def _json(request):
    body = json.loads(request.body)

    if not isinstance(body, dict):
        raise ValueError("Ожидается объект JSON.")

    return body


# Проверяет необязательный фильтр и убирает пробелы по краям значения.
def _optional_filter(payload, field):
    value = payload.get(field)
    if value is not None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Поле {field} должно содержать непустую строку.")
        return value.strip()

    return None


# Собирает обычные CSV-файлы и сортирует их по времени изменения, от новых к старым.
def _dataset_files():
    files = (file for file in DATASETS_DIR.glob("*.csv") if file.is_file() and not file.is_symlink())
    return sorted(files, key=lambda file: (file.stat().st_mtime_ns, file.name), reverse=True)


def _find_dataset(dataset_id):
    return next((file for file in _dataset_files() if file.stem == dataset_id), None)


def _metadata_path(file):
    return file.with_suffix(".csv.json")


# Формирует сведения о файле. Если сохранено исходное имя, возвращает его.
def _dataset_entry(file):
    name = file.name
    metadata = _metadata_path(file)
    if metadata.is_file() and not metadata.is_symlink():
        try:
            stored = json.loads(metadata.read_text(encoding="utf-8"))
            if isinstance(stored, dict) and isinstance(stored.get("name"), str) and stored["name"]:
                name = stored["name"]
        except (OSError, ValueError):
            pass

    return {
        "dataset_id": file.stem,
        "name": name,
        "modified_at": datetime.fromtimestamp(file.stat().st_mtime, UTC).isoformat(),
    }


# Удаляет CSV и его метаданные. При удалении датасета активной модели сбрасывает модель.
def _delete_datasets(files):
    global _active_model, _executor

    if _running_job is not None:
        return _error("Дождитесь завершения обучения перед удалением датасетов.", 409)
    for file in files:
        file.unlink()
        if _active_model and file.stem == _active_model["dataset_id"]:
            _active_model = None
            _executor = None
        _metadata_path(file).unlink(missing_ok=True)
    return JsonResponse({"deleted_files": len(files)})


# Использует время изменения и размер файла, чтобы обновить кэш при изменении CSV.
def _read_dataset_details(file):
    stat = file.stat()
    return _cached_dataset_details(file, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=32)
def _cached_dataset_details(file, modified_ns, size):
    return _dataset_details(file)


# Проверяет содержимое CSV, собирает сводку и отмечает серии, пригодные для обучения.
def _dataset_details(file):
    frame = DataParser(file).get_dataframe()
    required = frame[[*SERIES_COLUMNS, DATE_COLUMN, *HISTORY_COLUMNS]]

    if frame.empty or required.isna().any().any():
        raise ValueError("CSV должен содержать строки без пропусков в обязательных столбцах.")

    numeric = frame[HISTORY_COLUMNS]

    if numeric.lt(0).any().any() or numeric.eq(float("inf")).any().any():
        raise ValueError("Цена и объёмы продаж должны быть конечными неотрицательными числами.")

    empty = int(frame.replace(r"^\s*$", None, regex=True).isna().sum().sum())
    consecutive = frame.groupby(SERIES_COLUMNS)[DATE_COLUMN].diff().eq(WEEK)
    pairs = frame.assign(can_train=consecutive).groupby(SERIES_COLUMNS)["can_train"].any()
    return {
        "summary": {
            "row_count": len(frame),
            "column_count": len(frame.columns),
            "filled_cell_count": frame.size - empty,
            "empty_cell_count": empty,
        },
        "series": [
            {"region": region, "product_type": product_type, "can_train": bool(can_train)}
            for (region, product_type), can_train in pairs.items()
        ],
    }


# Обучает ансамбль на выбранных данных и делает его активным после успешного завершения.
def _train(job_id, dataset, region, product_type):
    global _running_job, _active_model, _executor

    def update_progress():
        with _lock:
            _jobs[job_id]["completed_models"] += 1

    try:
        parser = DataParser(dataset, region=region, product_type=product_type)
        executor = EnsembleExecutor(parser, update_progress)
        pairs = parser.get_available_series()
        if not pairs:
            raise ValueError("В датасете нет данных для обучения.")
        executor.execute(*pairs[0])
    except Exception as error:
        with _lock:
            _jobs[job_id].update(status="failed", error=str(error))
            _running_job = None
    else:
        with _lock:
            _executor = executor
            _active_model = {
                "job_id": job_id, "dataset_id": dataset.stem, "region": region, "product_type": product_type,
            }
            _jobs[job_id].update(status="succeeded")
            _running_job = None


urlpatterns = [
    path("api/datasets/", list_datasets),
    path("api/datasets/save/", save_dataset),
    path("api/datasets/delete", delete_dataset),
    path("api/datasets/current/", get_current_dataset),
    path("api/datasets/<str:dataset_id>/", dataset_detail),
    path("api/training/", train),
    path("api/training/<str:job_id>/", get_training_status),
    path("api/predictions/", get_predictions),
]
