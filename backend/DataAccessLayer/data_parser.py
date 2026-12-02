import os
import pandas

# Константы для управление чтением датасета и данными в нем. Названия колонок в датасете и константа с обозначением недельного интервала.
DEFAULT_DATASET_PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "datasets", "avocado_dataset.csv")
SERIES_COLUMNS = ["region", "type"]
DATE_COLUMN = "Date"
TARGET_COLUMN = "Total Volume"
HISTORY_COLUMNS = [
    TARGET_COLUMN,
    "AveragePrice",
    "4046",
    "4225",
    "4770",
    "Total Bags",
    "Small Bags",
    "Large Bags",
    "XLarge Bags",
]
WEEK = pandas.Timedelta(weeks=1)


# ООП класс для работы с датасетом. Обеспечивает доступ к данным и их преобразование в нужный формат.
class DataParser:
    # Сохраняет путь к CSV и фильтры. Данные читаются при первом обращении.
    def __init__(self, dataset_path=DEFAULT_DATASET_PATH, *, region=None, product_type=None):
        self.dataset_path = dataset_path
        self.region = region
        self.product_type = product_type
        self._dataset_cache = None

    # Публичный метод (геттер) для доступа в данным датасета. Возвращает копию данных для защиты оригинальных данных от изменений.
    def get_dataframe(self):
        return self._get_training_data().copy()

    # Возвращает общую информацию о полученном датасете.
    def get_dataset_info(self):
        data_frame = self._get_training_data()
        row_count, column_count = data_frame.shape
        empty_cell_count = int(data_frame.replace(r"^\s*$", pandas.NA, regex=True).isna().sum().sum())

        return {
            "row_count": row_count,
            "column_count": column_count,
            "filled_cell_count": data_frame.size - empty_cell_count,
            "empty_cell_count": empty_cell_count,
        }

    # Получение данных из колонок, которые перечислены в SERIES_COLUMNS
    def get_available_series(self):
        return list(
            self._get_training_data()[SERIES_COLUMNS].drop_duplicates().itertuples(index=False, name=None)
        )

    # Если указано число недель, проверяет, что в конце истории нет пропусков.
    def get_history(self, region, product_type, weeks=None):
        """Возвращает всю доступную историю пары или указанное число последних недель."""
        if weeks is not None and weeks < 1:
            raise ValueError("Количество недель должно быть положительным.")

        df = self._get_training_data()
        history = df.loc[(df["region"] == region) & (df["type"] == product_type)]

        if history.empty:
            raise ValueError(f"Для пары {region}/{product_type} нет данных.")

        if weeks is not None:
            history = history.tail(weeks)
            if len(history) != weeks or not history[DATE_COLUMN].diff().iloc[1:].eq(WEEK).all():
                raise ValueError(f"Для пары {region}/{product_type} требуется история за {weeks} недель подряд.")

        return history.reset_index(drop=True)

    # Приватный метод чтения датасета и заполнения уэша.
    def _read_dataframe(self):
        # Читаем датасет в DataFrame, разворачиваем списки в константах и получаем полный список нужных названий столбцов.
        data_frame = pandas.read_csv(self.dataset_path, dtype={column: "string" for column in SERIES_COLUMNS})
        columns = [*SERIES_COLUMNS, DATE_COLUMN, *HISTORY_COLUMNS]
        # Проверка соответствия списку колонок в конфигурации констант и в самом файле датасета.
        missing = set(columns).difference(data_frame.columns)

        #  Если есть несовпадения, отображаем ошибку.
        if missing:
            raise ValueError(f"В CSV отсутствуют обязательные столбцы: {', '.join(sorted(missing))}")

        for column in SERIES_COLUMNS:
            data_frame[column] = data_frame[column].str.strip().replace("", pandas.NA)

        # Форматирование дат.
        data_frame[DATE_COLUMN] = pandas.to_datetime(data_frame[DATE_COLUMN], format="%Y-%m-%d")

        # Преобразование списка HISTORY_COLUMNS в числа.
        for column in HISTORY_COLUMNS:
            data_frame[column] = pandas.to_numeric(data_frame[column])

        keys = [*SERIES_COLUMNS, DATE_COLUMN]

        # Проверка на дубликаты
        if data_frame.duplicated(keys).any():
            raise ValueError("Обнаружены повторяющиеся записи с одинаковыми регионом, типом товара и датой.")

        return data_frame.sort_values(keys, ignore_index=True)

    # Метод получения данных в DataFrame. Если кэш не пустой - берем из кэша. Если пустой (первый запуск), читаем файл датасета для заполнения кэша.
    def _get_training_data(self):
        if self._dataset_cache is None:
            frame = self._read_dataframe()
            if self.region is not None:
                frame = frame.loc[frame["region"] == self.region]
            if self.product_type is not None:
                frame = frame.loc[frame["type"] == self.product_type]
            self._dataset_cache = frame

        return self._dataset_cache
