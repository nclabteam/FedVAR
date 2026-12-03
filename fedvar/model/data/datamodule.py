"""Lightning data module over pre-extracted CLIP features of one client (or the server's test split)."""

import random
from typing import Optional

from pytorch_lightning import LightningDataModule
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from fedvar.model.data.feature_dataset import VideoFrameDataset


class FedVARDataModule(LightningDataModule):
    """Training data: one client's normal and abnormal lists. Test data: the shared test split.

    Every annotation file has one row per video: ``<relative/path> <start> <end> <label_id>``;
    the feature file is ``<frames_root>/<relative/path>.npy``. The annotation files may be
    ``None`` when a split is not needed (the server has no training lists, clients have no
    test list).
    """

    def __init__(
        self,
        frames_root: str,
        annotation_file_normal: Optional[str],
        annotation_file_anomaly: Optional[str],
        annotation_file_test: Optional[str],
        annotation_file_temporal_test: Optional[str],
        labels_file: str,
        num_classes: int,
        normal_id: int,
        num_segments: int = 32,
        seg_length: int = 16,
        batch_size: int = 32,
        batch_size_test: int = 1,
        num_workers: int = 0,
        pin_memory: bool = False,
        stride: int = 1,
        ncrops: int = 1,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.train_data_normal: Optional[Dataset] = None
        self.train_data_anomaly: Optional[Dataset] = None
        self.test_data: Optional[Dataset] = None

    @property
    def num_classes(self):
        return self.hparams.num_classes

    def _dataset(self, annotation_file, test_mode=False, temporal_annotation_file=None, labels_file=None):
        hp = self.hparams
        return VideoFrameDataset(
            root_path=hp.frames_root,
            annotationfile_path=annotation_file,
            normal_id=hp.normal_id,
            num_segments=hp.num_segments,
            frames_per_segment=hp.seg_length,
            test_mode=test_mode,
            ncrops=hp.ncrops,
            stride=hp.stride,
            temporal_annotation_file=temporal_annotation_file,
            labels_file=labels_file,
        )

    def setup(self, stage: Optional[str] = None):
        hp = self.hparams
        if stage in (None, "fit") and self.train_data_normal is None:
            self.train_data_normal = self._dataset(hp.annotation_file_normal)
            self.train_data_anomaly = self._dataset(hp.annotation_file_anomaly)
        if stage in (None, "test") and self.test_data is None:
            self.test_data = self._dataset(
                hp.annotation_file_test,
                test_mode=True,
                temporal_annotation_file=hp.annotation_file_temporal_test,
                labels_file=hp.labels_file,
            )

    def num_train_samples(self) -> int:
        return len(self.train_data_normal) + len(self.train_data_anomaly)

    def train_dataloader(self):
        # Oversample the smaller of the normal / abnormal sets so that every batch holds
        # batch_size / 2 videos of each (MIL formulation).
        normal, anomaly = self.train_data_normal, self.train_data_anomaly
        if len(normal) < len(anomaly):
            extra = random.choices(range(len(normal)), k=len(anomaly) - len(normal))
            normal = ConcatDataset([normal, Subset(normal, extra)])
        elif len(anomaly) < len(normal):
            extra = random.choices(range(len(anomaly)), k=len(normal) - len(anomaly))
            anomaly = ConcatDataset([anomaly, Subset(anomaly, extra)])

        def loader(dataset):
            return DataLoader(
                dataset=dataset,
                batch_size=self.hparams.batch_size // 2,
                num_workers=self.hparams.num_workers // 2,
                pin_memory=self.hparams.pin_memory,
                shuffle=True,
                drop_last=False,
            )

        return [loader(normal), loader(anomaly)]

    def test_dataloader(self):
        return DataLoader(
            dataset=self.test_data,
            batch_size=self.hparams.batch_size_test,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            drop_last=False,
        )
