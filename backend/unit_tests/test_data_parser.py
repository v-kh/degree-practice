import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd

from DataAccessLayer.data_parser import DataParser


class DataParserTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.dataset_path = Path(directory) / "sales.csv"
        self.columns = [
            "region", "type", "Date", "Total Volume", "AveragePrice",
            "4046", "4225", "4770", "Total Bags", "Small Bags",
            "Large Bags", "XLarge Bags", "note",
        ]
        self.rows = [
            [" North ", " conventional ", "2024-01-21", 30, 2.5, 1, 1, 1, 3, 1, 1, 1, ""],
            ["South", "conventional", "2024-01-07", 90, 2.5, 1, 1, 1, 3, 1, 1, 1, "ok"],
            ["North", "organic", "2024-01-07", 60, 2.5, 1, 1, 1, 3, 1, 1, 1, "ok"],
            ["North", "conventional", "2024-01-07", 10, 2.5, 1, 1, 1, 3, 1, 1, 1, "   "],
            ["North", "conventional", "2024-01-14", 20, 2.5, 1, 1, 1, 3, 1, 1, 1, "ok"],
            ["South", "conventional", "2024-01-21", 95, 2.5, 1, 1, 1, 3, 1, 1, 1, "ok"],
        ]
        self.parser = DataParser(self.dataset_path)

    def write_dataset(self):
        with self.dataset_path.open("w", newline="", encoding="utf-8") as dataset_file:
            writer = csv.writer(dataset_file)
            writer.writerow(self.columns)
            writer.writerows(self.rows)

    def test_dataframe_normalizes_and_sorts_rows(self):
        self.write_dataset()

        frame = self.parser.get_dataframe()

        self.assertEqual(frame["Total Volume"].tolist(), [10, 20, 30, 60, 90, 95])
        self.assertEqual(frame.loc[2, "Date"], pd.Timestamp("2024-01-21"))
        self.assertEqual(frame.loc[2, "AveragePrice"], 2.5)
        self.assertEqual(
            self.parser.get_available_series(),
            [("North", "conventional"), ("North", "organic"), ("South", "conventional")],
        )

    def test_filters_dataframe_by_region_and_product_type(self):
        self.write_dataset()

        for filters, expected_volumes in (
            ({"region": "North"}, [10, 20, 30, 60]),
            ({"product_type": "organic"}, [60]),
            ({"region": "North", "product_type": "conventional"}, [10, 20, 30]),
        ):
            with self.subTest(filters=filters):
                parser = DataParser(self.dataset_path, **filters)
                self.assertEqual(parser.get_dataframe()["Total Volume"].tolist(), expected_volumes)

    def test_dataset_info_counts_empty_and_whitespace_cells(self):
        self.write_dataset()

        self.assertEqual(
            self.parser.get_dataset_info(),
            {"row_count": 6, "column_count": 13, "filled_cell_count": 76, "empty_cell_count": 2},
        )

    def test_dataframe_is_a_copy_of_the_cached_data(self):
        self.write_dataset()
        frame = self.parser.get_dataframe()
        frame.loc[0, "Total Volume"] = -1
        self.dataset_path.unlink()

        self.assertEqual(self.parser.get_dataframe().loc[0, "Total Volume"], 10)

    def test_history_returns_the_latest_consecutive_weeks(self):
        self.write_dataset()

        full_history = self.parser.get_history("North", "conventional")
        recent_history = self.parser.get_history("North", "conventional", weeks=2)

        self.assertEqual(full_history["Total Volume"].tolist(), [10, 20, 30])
        pd.testing.assert_frame_equal(recent_history, full_history.iloc[1:].reset_index(drop=True))

    def test_history_rejects_unknown_series_and_invalid_week_ranges(self):
        self.write_dataset()

        for region, product_type, weeks, message in (
            ("North", "conventional", 0, "положительным"),
            ("Unknown", "conventional", None, "нет данных"),
            ("North", "conventional", 4, "4 недель подряд"),
            ("South", "conventional", 2, "2 недель подряд"),
        ):
            with self.subTest(region=region, product_type=product_type, weeks=weeks):
                with self.assertRaisesRegex(ValueError, message):
                    self.parser.get_history(region, product_type, weeks=weeks)

    def test_dataframe_rejects_missing_required_column(self):
        self.columns[3] = "volume"
        self.write_dataset()

        with self.assertRaisesRegex(ValueError, "Total Volume"):
            self.parser.get_dataframe()

    def test_dataframe_rejects_duplicate_series_dates_after_normalization(self):
        self.rows.append(["North", "conventional", *self.rows[0][2:]])
        self.write_dataset()

        with self.assertRaisesRegex(ValueError, "повторяющиеся записи"):
            self.parser.get_dataframe()
