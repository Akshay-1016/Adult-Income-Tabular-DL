from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import Config


# Adult dataset column names (UCI)
COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

NUMERIC_COLS = [
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]

CATEGORICAL_COLS = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]


@dataclass
class PreprocessOutput:
    X_num_train: np.ndarray
    X_cat_train: np.ndarray
    y_train: np.ndarray

    X_num_val: np.ndarray
    X_cat_val: np.ndarray
    y_val: np.ndarray

    X_num_test: np.ndarray
    X_cat_test: np.ndarray
    y_test: np.ndarray

    scaler: StandardScaler
    cat_maps: Dict[str, Dict[str, int]]
    cat_cardinalities: List[int]

    # For fairness auditing
    test_sex: np.ndarray
    test_race: np.ndarray

    # For feature importance / reporting
    numeric_cols: List[str]
    categorical_cols: List[str]


def _read_adult(path: str, is_test: bool) -> pd.DataFrame:
    """
    Reads adult.data / adult.test into a DataFrame.
    adult.test usually has a first header line and labels with a trailing '.'.
    """
    df = pd.read_csv(
        path,
        sep=",",
        header=None,
        names=COLUMNS,
        skiprows=1 if is_test else 0,
        engine="python",
    )

    # Strip whitespace from all object columns
    for col in COLUMNS:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()

    # Remove trailing '.' in test labels (if present)
    if is_test:
        df["income"] = df["income"].astype(str).str.replace(".", "", regex=False).str.strip()

    return df


def _clean_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace '?' with NaN and drop rows with missing values.
    """
    df = df.replace("?", np.nan)
    df = df.dropna(axis=0).reset_index(drop=True)
    return df


def _make_label(y: pd.Series) -> np.ndarray:
    """
    Robust label parsing:
    - strip spaces
    - remove trailing '.' if present
    Converts >50K to 1, everything else to 0.
    """
    y_clean = y.astype(str).str.strip().str.replace(".", "", regex=False)
    return (y_clean == ">50K").astype(np.int64).to_numpy()


def _build_cat_maps(train_df: pd.DataFrame) -> Tuple[Dict[str, Dict[str, int]], List[int]]:
    """
    Build category->id mappings using TRAIN only (avoid leakage).
    Reserve id=0 for unknown categories.
    """
    cat_maps: Dict[str, Dict[str, int]] = {}
    cardinals: List[int] = []

    for col in CATEGORICAL_COLS:
        uniques = sorted(train_df[col].unique().tolist())
        mp = {"__UNK__": 0}
        for i, val in enumerate(uniques, start=1):
            mp[val] = i
        cat_maps[col] = mp
        cardinals.append(len(mp))

    return cat_maps, cardinals


def _encode_cats(df: pd.DataFrame, cat_maps: Dict[str, Dict[str, int]]) -> np.ndarray:
    """
    Encode categorical columns as integer IDs for embeddings.
    Unknown category -> 0
    """
    X_cat = np.zeros((len(df), len(CATEGORICAL_COLS)), dtype=np.int64)
    for j, col in enumerate(CATEGORICAL_COLS):
        mp = cat_maps[col]
        X_cat[:, j] = df[col].map(lambda v: mp.get(v, 0)).astype(np.int64).to_numpy()
    return X_cat


def load_and_preprocess() -> PreprocessOutput:
    cfg = Config()

    # 1) Read raw
    train_df = _read_adult(str(cfg.TRAIN_FILE), is_test=False)
    test_df = _read_adult(str(cfg.TEST_FILE), is_test=True)

    # 2) Clean missing values
    train_df = _clean_missing(train_df)
    test_df = _clean_missing(test_df)

    # 3) Split train into train/val
    train_df, val_df = train_test_split(
        train_df,
        test_size=cfg.VALIDATION_SPLIT,
        random_state=cfg.RANDOM_SEED,
        stratify=train_df["income"],
    )

    # 4) Labels
    y_train = _make_label(train_df["income"])
    y_val = _make_label(val_df["income"])
    y_test = _make_label(test_df["income"])

    # 5) Categorical mappings from train only
    cat_maps, cat_cardinalities = _build_cat_maps(train_df)

    X_cat_train = _encode_cats(train_df, cat_maps)
    X_cat_val = _encode_cats(val_df, cat_maps)
    X_cat_test = _encode_cats(test_df, cat_maps)

    # 6) Scale numeric (fit on train only)
    scaler = StandardScaler()
    X_num_train = scaler.fit_transform(train_df[NUMERIC_COLS].to_numpy(dtype=np.float32))
    X_num_val = scaler.transform(val_df[NUMERIC_COLS].to_numpy(dtype=np.float32))
    X_num_test = scaler.transform(test_df[NUMERIC_COLS].to_numpy(dtype=np.float32))

    # 7) Keep group columns for fairness audit (from cleaned test_df)
    # Make sure they are clean for display
    test_sex = test_df["sex"].astype(str).str.strip().to_numpy()
    test_race = test_df["race"].astype(str).str.strip().to_numpy()

    return PreprocessOutput(
        X_num_train=X_num_train,
        X_cat_train=X_cat_train,
        y_train=y_train,
        X_num_val=X_num_val,
        X_cat_val=X_cat_val,
        y_val=y_val,
        X_num_test=X_num_test,
        X_cat_test=X_cat_test,
        y_test=y_test,
        scaler=scaler,
        cat_maps=cat_maps,
        cat_cardinalities=cat_cardinalities,
        test_sex=test_sex,
        test_race=test_race,
        numeric_cols=NUMERIC_COLS,
        categorical_cols=CATEGORICAL_COLS,
    )


if __name__ == "__main__":
    out = load_and_preprocess()
    print("Preprocess OK ✅")
    print("Train:", out.X_num_train.shape, out.X_cat_train.shape, out.y_train.shape)
    print("Val  :", out.X_num_val.shape, out.X_cat_val.shape, out.y_val.shape)
    print("Test :", out.X_num_test.shape, out.X_cat_test.shape, out.y_test.shape)
    print("Cat cardinalities:", out.cat_cardinalities)
    print("Numeric cols:", out.numeric_cols)
    print("Categorical cols:", out.categorical_cols)
    print("Test sex unique:", np.unique(out.test_sex))
    print("Test race unique:", np.unique(out.test_race))