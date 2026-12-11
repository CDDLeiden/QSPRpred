"""QSPRpred wrapper for RandomNets models.

The model (`RandomNetsModel`) and the training dataset (`FpsDataset`) are imported
from the `randomnets` package (https://github.com/EBjerrum/RandomNets). This module
only holds the QSPRpred integration: the `Randomnets` model wrapper and the data
plumbing that hands QSPRpred's descriptor matrices to the upstream model.
"""

import os
from typing import Any

import numpy as np
import pandas as pd
import pytorch_lightning
import torch
from pytorch_lightning import loggers as pl_loggers
from torch.utils.data import DataLoader, Dataset

try:
    from randomnets.datamodule import FpsDataset
    from randomnets.model import RandomNetsModel
except ModuleNotFoundError as exc:
    if exc.name != "randomnets":
        raise
    raise ModuleNotFoundError(
        "The Randomnets model requires the randomnets package. Install it with: "
        "pip install git+https://github.com/EBjerrum/RandomNets.git",
        name=exc.name,
    ) from exc

from ....data.sampling.splits import DataSplit
from ....data.tables.qspr import QSPRTable
from ....models.early_stopping import EarlyStoppingMode
from ....models.model import QSPRModel


class Randomnets(QSPRModel):
    """QSPRpred wrapper for the RandomNets implicit ensemble model.

    Supports single-task regression. Training runs for a fixed number of epochs
    with a one-cycle learning rate schedule; early stopping is not supported.

    Attributes:
        patience (int): kept for interface compatibility, not used
        tol (float): kept for interface compatibility, not used
        nDim (int): number of input features
    """
    def __init__(
        self,
        base_dir: str,
        name: str | None = None,
        parameters: dict | None = None,
        random_state: int | None = None,
        autoload: bool = True,
        patience: int = 50,
        tol: float = 0,
    ):
        """Initialize a Randomnets model.

        Args:
            base_dir (str): base directory of the model
            name (str): name of the model
            parameters (dict): parameters of the model, see `loadEstimator` for the
                recognized keys; `batch_size` (default 8) sets the training batch
                size
            random_state (int): seed for the input masks and weight initialization
            autoload (bool): whether to load the estimator from file on init
            patience (int): kept for interface compatibility, not used
            tol (float): kept for interface compatibility, not used
        """
        self.patience = patience
        self.tol = tol
        self.nDim = None
        super().__init__(
            base_dir,
            Randomnets,
            name,
            parameters,
            autoload=autoload,
            random_state=random_state,
        )
        self.parameters = parameters

    @property
    def supportsEarlyStopping(self) -> bool:
        """Whether the model supports early stopping or not."""
        return False

    def initFromData(self, data: QSPRTable | None, pipeline: Any = None):
        """Initialize the model from dataset and pipeline."""
        super().initFromData(data, pipeline)
        if pipeline is not None and pipeline.featureNames is not None:
            self.nDim = len(pipeline.featureNames)
        else:
            self.nDim = len(data.getDescriptorNames())

    def loadEstimator(self, params: dict | None = None) -> object:
        """Create a new `RandomNetsModel`.

        Recognized keys in `params`: `n_epochs` (5), `n_hidden_layers` (1),
        `dim` (1024), `max_lr` (1e-4), `n_nns` (25), `mask_thr` (0.5) and
        `random_state` (the model's random state).
        """
        if self.nDim is None:
            return "Uninitialized model."
        n_epochs = 5
        n_hidden_layers = 1
        dim = 1024
        max_lr = 1e-4
        n_nns = 25
        mask_thr = 0.5
        random_state = getattr(self, "randomState", None)
        if params is not None:
            n_epochs = params.get("n_epochs", n_epochs)
            n_hidden_layers = params.get("n_hidden_layers", n_hidden_layers)
            dim = params.get("dim", dim)
            max_lr = params.get("max_lr", max_lr)
            n_nns = params.get("n_nns", n_nns)
            mask_thr = params.get("mask_thr", mask_thr)
            random_state = params.get("random_state", random_state)
        self._seed(random_state)
        return RandomNetsModel(
            max_epochs=n_epochs,
            mask_thr=mask_thr,
            n_nns=n_nns,
            in_dim=self.nDim,
            n_hidden_layers=n_hidden_layers,
            dim=dim,
            max_lr=max_lr,
        )

    @staticmethod
    def _seed(random_state: int | None):
        """Seed torch and numpy before creating a `RandomNetsModel`.

        `RandomNetsModel` does not seed itself; seeding first makes the random input
        masks and the weight initialization reproducible for a given random state.
        """
        if random_state is not None:
            torch.manual_seed(random_state)
            np.random.seed(random_state)

    def loadEstimatorFromFile(
        self, params: dict | None = None, fallback_load: bool = True
    ) -> object:
        """Load estimator from file.

        Args:
            params (dict): parameters
            fallback_load (bool):
                if `True`, init estimator from `params` if no estimator found at path

        Returns:
            estimator (object): estimator instance
        """
        path = f"{self.outPrefix}_weights.pkg"
        estimator = self.loadEstimator(params)
        if isinstance(estimator, str):
            return estimator
        # the state dict includes the input masks, a persistent buffer
        if os.path.exists(path):
            estimator.load_state_dict(torch.load(path, map_location="cpu"))
        elif not fallback_load:
            raise FileNotFoundError(
                f"No estimator found at {path}, "
                f"loading estimator weights from file failed."
            )
        return estimator

    def saveEstimator(self) -> str:
        """Save the estimator weights and input masks.

        Returns:
            str: path to the saved estimator
        """
        path = f"{self.outPrefix}_weights.pkg"
        if isinstance(self.estimator, str):
            # just save the estimator message
            with open(path, "w") as f:
                f.write(self.estimator)
        else:
            torch.save(self.estimator.state_dict(), path)
        return path

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.DataFrame | np.ndarray,
        estimator: Any | None = None,
        mode: EarlyStoppingMode = EarlyStoppingMode.NOT_RECORDING,
        split: DataSplit | None = None,
        **kwargs,
    ):
        """See `QSPRModel.fit`."""
        if self.task.isMultiTask():
            raise NotImplementedError(
                "Multitask modelling is not implemented for this model."
            )
        estimator = self.estimator if estimator is None else estimator
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if estimator.in_dim != X.shape[1]:
            # the input masks are sized to the features, so rebuild the estimator
            # with the same hyperparameters when the number of features changed
            # (e.g. after refitting the feature filters of the pipeline)
            self.nDim = X.shape[1]
            replace_own = estimator is self.estimator
            self._seed(getattr(self, "randomState", None))
            estimator = RandomNetsModel(**{**estimator.hparams, "in_dim": self.nDim})
            if replace_own:
                self.estimator = estimator
        y = y if isinstance(y, pd.DataFrame) else pd.DataFrame(y)
        # single task, so the one target column gets a fixed name for the data module
        y = y.set_axis([QSPRpredDataModule.TARGET_COLUMN], axis=1)

        X.to_parquet(self.outDir + "/train_X.parquet")
        y.to_parquet(self.outDir + "/train_y.parquet")
        if X.isna().any().any():
            raise ValueError("Randomnets model cannot handle nan values.")

        # take the ensemble size from the estimator, which may have been created
        # with other parameters than this model's (e.g. during optimization)
        n_nns = estimator.n_nns
        batch_size = self.parameters.get("batch_size", 8) if self.parameters else 8
        seed = getattr(self, "randomState", None)
        seed = seed if seed is not None else 0
        data_module = QSPRpredDataModule(
            self.outDir + "/train_X.parquet",
            self.outDir + "/train_y.parquet",
            batch_size,
            n_nns,
            0,
            True,
            0.1,
            seed,
        )
        data_module.setup(None)

        validate = self.parameters.get("validate", True) if self.parameters else True

        tb_logger = pl_loggers.TensorBoardLogger(
            save_dir=self.outDir, default_hp_metric=None
        )
        trainer = pytorch_lightning.Trainer(
            max_epochs=estimator.max_epochs,
            devices="auto",
            log_every_n_steps=10,
            logger=tb_logger,
            enable_progress_bar=False,
            limit_val_batches=1.0 if validate else 0,
        )

        trainer.fit(estimator, data_module)

        return estimator

    def predict(
        self, X: pd.DataFrame | np.ndarray | QSPRTable, estimator: Any = None
    ) -> np.ndarray:
        """See `QSPRModel.predict`."""
        estimator = self.estimator if estimator is None else estimator
        scores = self.predictProba(X, estimator)
        if self.task.isClassification():
            raise ValueError("Classification models not supported at present.")
        else:
            return scores[0]

    def predictProba(
        self, X: pd.DataFrame | np.ndarray | QSPRTable, estimator: Any = None
    ) -> list[np.ndarray]:
        """See `QSPRModel.predictProba`."""
        estimator = self.estimator if estimator is None else estimator
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        dl = DataLoader(
            InDataset(X),
            batch_size=8,
            num_workers=4,
            shuffle=False,
            drop_last=False,
        )

        result, _ = estimator.predict_dataloader(dl, std=True)

        return [result.numpy().reshape((-1, 1))]


class InDataset(Dataset):
    """Dataset of feature rows only, for prediction.

    Yields batches shaped like `FpsDataset`'s, with empty target and sample mask,
    so `RandomNetsModel.predict_dataloader` can consume them.
    """
    def __init__(self, data: pd.DataFrame):
        self.data = data.copy(deep=True)
        fps = self.data.to_numpy().astype(float)
        self.data["fps"] = list(fps)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        fp1 = torch.tensor(self.data["fps"].iloc[idx], dtype=torch.float)
        return fp1, [], []


class QSPRpredDataModule(pytorch_lightning.LightningDataModule):
    """Training data module that reads features and targets prepared by QSPRpred.

    Counterpart of `randomnets.datamodule.FpsDatamodule`, which computes
    fingerprints from SMILES itself; here the features are taken verbatim from the
    descriptor matrix QSPRpred passes to `Randomnets.fit`.
    """
    TARGET_COLUMN = "target"

    def __init__(
        self,
        file_X,
        file_y,
        batch_size,
        n_nns=25,
        sample_mask_thr=0.0,
        dedicated_val=True,
        val_sample_size=0.25,
        random_seed=0,
    ):
        super().__init__()
        self.file_X = file_X
        self.file_y = file_y
        self.batch_size = batch_size
        self.n_nns = n_nns
        self.sample_mask_thr = sample_mask_thr
        self.dedicated_val = dedicated_val
        self.val_sample_size = val_sample_size
        self.random_seed = random_seed
        self.features_column = "fps"
        self.sample_mask_column = "sample_mask"
        self.num_worker = 4
        self.save_hyperparameters()

    def setup(self, stage):
        if hasattr(self, "data"):
            return
        X = pd.read_parquet(self.file_X)
        y = pd.read_parquet(self.file_y)

        self.data = pd.concat([X, y], axis=1)
        if self.data.isnull().values.any():
            raise ValueError(
                "Null values in dataset; not supported by the randomnets algorithm."
            )
        fps = X.to_numpy().astype(float)
        self.data[self.features_column] = list(fps)

        # Indices of the ensemble members each sample is used to train. Seeded so
        # the assignment is reproducible for a given random_seed.
        if self.random_seed is not None:
            np.random.seed(self.random_seed)
        self.data[self.sample_mask_column] = [
            np.sort(
                np.random.choice(
                    range(self.n_nns),
                    max(int(self.n_nns * (1 - self.sample_mask_thr)), 1),
                    replace=False,
                )
            ) for _ in range(len(self.data))
        ]
        self.data_train = self.data

    def train_dataloader(self, shuffle=True):
        dataset = FpsDataset(
            self.data_train,
            feature_column=self.features_column,
            target_column=self.TARGET_COLUMN,
            sample_mask_column=self.sample_mask_column,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_worker,
            shuffle=shuffle,
            drop_last=True,
        )
