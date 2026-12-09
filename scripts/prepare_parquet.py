"""Apply the EDA cleaning rules and save the resulting tables in Parquet."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


def apply_eda_cleaning(frame: pd.DataFrame) -> None:
    """Clean numerical fields in place and flag available query/title text."""
    nonnegative = (
        "price", "item_age_days", "user_views_7d", "user_item_views_7d",
        "user_logcat_views_7d", "user_item_hours_since_view",
        "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    )
    probabilities = ("pctr", "user_logcat_view_share_7d")
    flags = ("user_known", "user_history_present")
    for column in (*nonnegative, *probabilities, *flags):
        values = frame[column]
        if column in flags:
            valid = values.isin([0, 1])
        elif column in probabilities:
            valid = values.between(0, 1)
        else:
            valid = values.ge(0)
        invalid = values.notna() & ~valid
        if invalid.any():
            frame[column + "_raw"] = values
            frame[column] = values.mask(invalid)

    for column in ("query", "title"):
        text = frame[column].fillna("").str.replace("[скрыто]", " ", regex=False)
        frame[column + "_available"] = text.str.strip().ne("")


def convert(source: Path, destination: Path) -> None:
    string_columns = ["search_id", "item_id", "query", "title"]
    frame = pd.read_csv(
        source, dtype={name: "string[pyarrow]" for name in string_columns},
        keep_default_na=False, na_values=[""], float_precision="round_trip",
    )
    apply_eda_cleaning(frame)
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / destination.name
        frame.to_parquet(temporary, engine="pyarrow", compression="zstd", index=False)
        # Verify keys, row order, missing values and floating-point precision.
        pd.testing.assert_frame_equal(frame, pd.read_parquet(temporary), check_exact=True)
        temporary.replace(destination)
    print(f"{destination.name}: {len(frame):,} rows")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "data"
    (root / "processed").mkdir(exist_ok=True)
    for split in ("train", "test"):
        convert(root / "raw" / f"{split}.csv.gz", root / "processed" / f"{split}.parquet")
