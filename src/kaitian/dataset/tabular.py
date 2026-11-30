from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

import polars as pl
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    ShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)

from ..logger import logger
from .__proto__ import DatasetProto, Trainset


class TabularDataset(DatasetProto[pl.DataFrame]):
    def __init__(
        self,
        stream: pl.LazyFrame,
        target: str | None,
        nfold: int | None = 5,
        seed: int = 42,
        group: str | None = None,
        stratify: bool = False,
    ) -> None:
        if nfold is not None and nfold < 2:
            raise ValueError("折数 nfold 至少为 2")
        if stratify and target is None:
            raise ValueError("分层切分需要提供目标列 target")
        required_columns = []
        if stratify and target is not None:
            required_columns.append(target)
        if nfold is not None and group is not None:
            required_columns.append(group)
        missing_columns = set(required_columns) - set(stream.collect_schema().names())
        if missing_columns:
            raise ValueError(f"缺少必要的列: {sorted(missing_columns)}")
        self.stream = stream.with_row_index("__kaitian_index")
        self.target = target
        self.nfold = nfold
        self.seed = seed
        self.group = group
        self.stratify = stratify
        self._splits: list[tuple[Any, Any]]
        self._split()

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        target: str | None,
        nfold: int | None = 5,
        seed: int = 42,
        group: str | None = None,
        stratify: bool = False,
        **read_kwargs,
    ) -> Self:
        return cls(
            stream=pl.scan_csv(path, **read_kwargs),
            target=target,
            nfold=nfold,
            seed=seed,
            group=group,
            stratify=stratify,
        )

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        target: str | None,
        nfold: int | None = 5,
        seed: int = 42,
        group: str | None = None,
        stratify: bool = False,
        **read_kwargs,
    ) -> Self:
        return cls(
            stream=pl.scan_parquet(path, **read_kwargs),
            target=target,
            nfold=nfold,
            seed=seed,
            group=group,
            stratify=stratify,
        )

    def _split(self) -> None:
        split_columns = ["__kaitian_index"]
        if self.stratify and self.target is not None:
            split_columns.append(self.target)
        if self.nfold is not None and self.group is not None:
            split_columns.append(self.group)
        frame = self.stream.select(split_columns).collect()
        split_count = 2 if self.nfold is None else self.nfold
        if frame.height < split_count:
            raise ValueError("数据集行数不能少于实际划分数量")

        if self.nfold is None:
            # 随机抽样
            if self.stratify:
                assert self.target is not None
                if self.group is not None:
                    logger.warning("单次分层划分将忽略 group 参数")
                splits = StratifiedShuffleSplit(
                    n_splits=1,
                    test_size=0.2,
                    random_state=self.seed,
                ).split(
                    X=frame,
                    y=frame[self.target],
                )
            else:
                if self.target is not None:
                    logger.warning("单次随机划分将忽略 target 参数")
                if self.group is not None:
                    logger.warning("单次随机划分将忽略 group 参数")
                splits = ShuffleSplit(
                    n_splits=1,
                    test_size=0.2,
                    random_state=self.seed,
                ).split(frame)
        elif self.stratify:
            # N 折分层抽样
            assert self.target is not None
            if self.group is not None:
                splits = StratifiedGroupKFold(
                    n_splits=split_count,
                    shuffle=True,
                    random_state=self.seed,
                ).split(
                    X=frame,
                    y=frame[self.target],
                    groups=frame[self.group],
                )
            else:
                splits = StratifiedKFold(
                    n_splits=split_count,
                    shuffle=True,
                    random_state=self.seed,
                ).split(
                    X=frame,
                    y=frame[self.target],
                )
        elif self.group is not None:
            # N 折分组抽样
            splits = GroupKFold(
                n_splits=split_count,
                shuffle=True,
                random_state=self.seed,
            ).split(
                X=frame,
                groups=frame[self.group],
            )
        else:
            # N 折抽样
            splits = KFold(
                n_splits=split_count,
                shuffle=True,
                random_state=self.seed,
            ).split(frame)
        self._splits = list(splits)

    def __getitem__(self, index: int) -> Trainset[pl.DataFrame]:
        if index < 0 or index >= len(self):
            raise IndexError(f"折索引 fold 必须在 0 到 {len(self) - 1} 之间")

        train_idx, valid_idx = self._splits[index]
        dtrain = (
            self.stream.filter(pl.col("__kaitian_index").is_in(train_idx))
            .drop("__kaitian_index")
            .collect()
        )
        dvalid = (
            self.stream.filter(pl.col("__kaitian_index").is_in(valid_idx))
            .drop("__kaitian_index")
            .collect()
        )
        return Trainset(dtrain=dtrain, dvalid=dvalid)

    def __iter__(self) -> Iterator[Trainset[pl.DataFrame]]:
        for idx in range(1 if self.nfold is None else self.nfold):
            yield self[idx]

    def __len__(self) -> int:
        return 1 if self.nfold is None else self.nfold
