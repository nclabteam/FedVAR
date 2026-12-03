"""Lightning wrapper around the FedVAR base network: training step, test metrics and plots.

Adapted from AnomalyCLIP (Zanella et al., CVIU 2024). FedVAR changes:
- the normality prototype is not computed here; it is passed in with ``set_prototype``
  (see ``fedvar/prototype.py``),
- only the learnable prompt context ``t_ctx`` and the temporal module are trained
  (paper Sec. 4.2, theta = {t_ctx, T}).
"""

import json
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
from pytorch_lightning import LightningModule  # noqa: E402
from torchmetrics import (  # noqa: E402
    AUROC,
    ROC,
    AveragePrecision,
    ConfusionMatrix,
    F1Score,
    MeanMetric,
    PrecisionRecallCurve,
)
from torchmetrics.classification import Accuracy, MulticlassAUROC, Precision  # noqa: E402

from fedvar.model.models.components.network import FedVARNet  # noqa: E402
from fedvar.model.models.components.loss import ComputeLoss  # noqa: E402


class FedVARModule(LightningModule):
    def __init__(
        self,
        net: FedVARNet,
        loss: ComputeLoss,
        optimizer: Callable[..., torch.optim.Optimizer],
        lr: float,
        prompt_learner_ratio: float,
        temporal_model_ratio: float,
        num_classes: int,
        output_dir: str = ".",
    ):
        super().__init__()

        self.net = net
        self.criterion = loss
        self.optimizer = optimizer
        self.lr = lr
        self.prompt_learner_ratio = prompt_learner_ratio
        self.temporal_model_ratio = temporal_model_ratio
        self.num_classes = num_classes

        # Where metrics and plots are written, and the round they belong to (set by the server)
        self.output_dir = output_dir
        self.fl_round = 0
        self.total_fl_rounds = 0

        # Normality prototype m used to re-centre features (set before fit / test)
        self.ncentroid = None

        # Freeze everything, then unfreeze the trainable parameters theta = {t_ctx, T}
        for p in self.net.parameters():
            p.requires_grad = False
        self.net.prompt_learner.ctx.requires_grad = True
        for p in self.net.temporal_model.parameters():
            p.requires_grad = True

        self.test_step_outputs = []
        self.train_loss = MeanMetric()

        self.roc = ROC(task="binary")
        self.auroc = AUROC(task="binary")
        self.pr_curve = PrecisionRecallCurve(task="binary")
        self.average_precision = AveragePrecision(task="binary")
        self.f1 = F1Score(task="binary")
        self.confmat = ConfusionMatrix(task="multiclass", num_classes=num_classes, normalize="true")
        self.pr = Precision(task="binary")
        self.top1_accuracy = Accuracy(task="multiclass", num_classes=num_classes, top_k=1, average=None)
        self.top5_accuracy = Accuracy(task="multiclass", num_classes=num_classes, top_k=5, average=None)
        self.mc_auroc = MulticlassAUROC(num_classes=num_classes, average=None, thresholds=None)
        self.mc_aupr = AveragePrecision(task="multiclass", num_classes=num_classes, average=None)

    def set_prototype(self, ncentroid: torch.Tensor):
        self.ncentroid = ncentroid.float()

    def set_round(self, fl_round: int, total_fl_rounds: int):
        self.fl_round = fl_round
        self.total_fl_rounds = total_fl_rounds

    def get_train_loss(self):
        return self.train_loss.compute()

    def forward(self, image_features, labels, ncentroid, segment_size: int = 1, test_mode: bool = False):
        return self.net(image_features, labels, ncentroid, segment_size, test_mode)

    def _check_prototype(self):
        if self.ncentroid is None:
            raise RuntimeError("No normality prototype set; call set_prototype() before fit/test.")
        self.ncentroid = self.ncentroid.to(self.device)

    def on_train_start(self):
        self._check_prototype()

    def on_test_start(self):
        self._check_prototype()

    def model_step(self, batch: Any):
        nbatch, abatch = batch
        nimage_features, nlabel = nbatch
        aimage_features, alabel = abatch
        image_features = torch.cat((aimage_features, nimage_features), 0)
        labels = torch.cat((alabel, nlabel), 0)

        (logits, logits_topk, scores, idx_topk_abn, idx_topk_nor, idx_bottomk_abn) = self.forward(
            image_features, labels, ncentroid=self.ncentroid
        )
        return logits, logits_topk, labels, scores, idx_topk_abn, idx_topk_nor, idx_bottomk_abn

    def training_step(self, batch: Any, batch_idx: int):
        (similarity, similarity_topk, labels, scores, idx_topk_abn, idx_topk_nor, idx_bottomk_abn) = (
            self.model_step(batch)
        )
        loss, *_ = self.criterion(
            similarity, similarity_topk, labels, scores, idx_topk_abn, idx_topk_nor, idx_bottomk_abn
        )
        self.train_loss(loss)
        return {"loss": loss}

    def test_step(self, batch: Any, batch_idx: int):
        image_features, labels, label, segment_size, path = batch
        image_features = image_features.to(self.device)
        labels = labels.squeeze(0).to(self.device)

        # similarity: projections on the anomaly directions; abnormal_scores: temporal model output
        similarity, abnormal_scores = self.forward(
            image_features, labels, self.ncentroid, segment_size, test_mode=True
        )

        # p(c | A) and joint p(A, c) = p(A) * p(c | A) (paper Eq. 5)
        softmax_similarity = torch.softmax(similarity, dim=1)
        class_probs = softmax_similarity * abnormal_scores.unsqueeze(1)

        # Remove padded frames
        num_labels = labels.shape[0]
        class_probs = class_probs[:num_labels]
        abnormal_scores = abnormal_scores[:num_labels]

        self.test_step_outputs.append(
            {"abnormal_scores": abnormal_scores, "labels": labels, "class_probs": class_probs}
        )

    def on_test_epoch_end(self):
        abnormal_scores = torch.cat([o["abnormal_scores"] for o in self.test_step_outputs])
        labels = torch.cat([o["labels"] for o in self.test_step_outputs])
        class_probs = torch.cat([o["class_probs"] for o in self.test_step_outputs])
        self.test_step_outputs.clear()

        num_classes = self.trainer.datamodule.num_classes
        normal_idx = self.trainer.datamodule.hparams.normal_id

        # add normal probability to the class probabilities
        normal_probs = 1 - abnormal_scores
        normal_probs = normal_probs.unsqueeze(1)  # Add a new dimension to match class_probs shape
        class_probs = torch.cat(
            (
                class_probs[:, :normal_idx],
                normal_probs,
                class_probs[:, normal_idx:],
            ),
            dim=1,
        )

        labels_binary = torch.where(labels == normal_idx, 0, 1)

        fpr, tpr, thresholds = self.roc(abnormal_scores, labels_binary)
        auc_roc = self.auroc(abnormal_scores, labels_binary)

        optimal_idx = np.argmax(tpr.cpu().data.numpy() - fpr.cpu().data.numpy())
        optimal_threshold = thresholds[optimal_idx]

        precision, recall, thresholds = self.pr_curve(abnormal_scores, labels_binary)
        auc_pr = self.average_precision(abnormal_scores, labels_binary)

        class_probs_without_normal = torch.cat(
            (class_probs[:, :normal_idx], class_probs[:, normal_idx + 1 :]),
            dim=1,
        )

        # select predictions based on abnormal score and class probabilities
        y_pred = []
        for i in range(len(abnormal_scores)):
            if abnormal_scores[i] < optimal_threshold:
                y_pred.append(normal_idx)
            else:
                pred = torch.argmax(class_probs_without_normal[i])
                if pred >= normal_idx:
                    pred += 1
                y_pred.append(pred)
        y_pred = torch.tensor(y_pred).to(self.device)

        # compute top1, top5, and auc roc for each class
        top1_accuracy = torch.zeros(num_classes)
        top5_accuracy = torch.zeros(num_classes)

        top1_preds = torch.max(class_probs_without_normal, dim=1)[1]
        top1_preds = torch.where(top1_preds >= normal_idx, top1_preds + 1, top1_preds)
        top1_preds = torch.where(y_pred == normal_idx, normal_idx, top1_preds)
        top5_preds = torch.topk(class_probs_without_normal, k=5, dim=1)[1]
        top5_preds = torch.where(top5_preds >= normal_idx, top5_preds + 1, top5_preds)
        # if y_pred == normal_idx, then top5_preds = [normal_idx, top5_preds[0], top5_preds[1], top5_preds[2], top5_preds[3]], else top5_preds = top5_preds
        top5_preds = torch.where(
            y_pred.unsqueeze(1) == normal_idx,
            torch.cat(
                (
                    torch.tensor([normal_idx])
                    .unsqueeze(0)
                    .expand(top5_preds.shape[0], -1)
                    .to(self.device),
                    top5_preds[:, :4],
                ),
                dim=1,
            ),
            top5_preds,
        )

        for class_idx in range(num_classes):
            class_mask = (labels == class_idx).bool()
            class_preds = top1_preds[class_mask]
            class_labels = labels[class_mask]
            top1_accuracy[class_idx] = (class_preds == class_labels).float().mean()
            top5_accuracy[class_idx] = (
                (top5_preds[class_mask] == class_labels.view(-1, 1)).any(dim=1).float().mean()
            )

        mc_auroc = self.mc_auroc(class_probs, labels)
        mc_aupr = self.mc_aupr(class_probs, labels)

        mc_auroc_without_normal = torch.cat((mc_auroc[:normal_idx], mc_auroc[normal_idx + 1 :]))
        mc_auroc_without_normal[mc_auroc_without_normal == 0] = torch.nan
        mean_mc_auroc = torch.nanmean(mc_auroc_without_normal)

        mc_aupr_without_normal = torch.cat((mc_aupr[:normal_idx], mc_aupr[normal_idx + 1 :]))
        mc_aupr_without_normal[mc_aupr_without_normal == 0] = torch.nan
        mean_mc_aupr = torch.nanmean(mc_aupr_without_normal)

        save_dir = Path(self.output_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        labels_df = pd.read_csv(self.trainer.datamodule.hparams.labels_file)
        class_names = labels_df["name"].tolist()

        metrics = {
            "epoch": self.trainer.current_epoch,
            "auc_roc": auc_roc.item(),
            "auc_pr": auc_pr.item(),
            "mean_mc_auroc": mean_mc_auroc.item(),
            "mean_mc_aupr": mean_mc_aupr.item(),
            "mc_auroc": mc_auroc.tolist(),
            "mc_aupr": mc_aupr.tolist(),
            "top1_accuracy": top1_accuracy.tolist(),
            "top5_accuracy": top5_accuracy.tolist(),
            "optimal_threshold": optimal_threshold.item(),
        }

        with open(save_dir / f"metrics_round_{self.fl_round}.json", "w") as fp:
            json.dump(metrics, fp, indent=4, sort_keys=True)

        if self.fl_round == self.total_fl_rounds:
            # Plots for the final round only
            save_dir = save_dir / "experiment_final_results"
            save_dir.mkdir(parents=True, exist_ok=True)
            
            f1_scores = {}
            for i in range(10):
                thresh = (i + 1) / 10
                y_pred_binary = torch.where(abnormal_scores < thresh, 0, 1)
                f1_scores[thresh] = self.f1(y_pred_binary, labels_binary)

            # PR-Curve plot
            recall = recall.cpu().data.numpy()
            precision = precision.cpu().data.numpy()
            plt.style.use("ggplot")
            fig, ax = plt.subplots()
            plt.style.use("ggplot")
            plt.ylim(0, 1.1)
            plt.plot(recall, precision, color="red")
            plt.title(f"PR Curve: {auc_pr*100:.2f}")
            plt.ylabel("Precision")
            plt.xlabel("Recall")
            fig_file = save_dir / "PR.png"
            plt.savefig(fig_file)
            plt.close()

            # ROC-Curve plot
            fpr = fpr.cpu().data.numpy()
            tpr = tpr.cpu().data.numpy()
            plt.style.use("ggplot")
            fig, ax = plt.subplots()
            plt.style.use("ggplot")
            plt.ylim(0, 1.1)
            plt.plot(fpr, tpr, color="blue")
            plt.title(f"ROC Curve: {auc_roc*100:.2f}")
            plt.ylabel("True Positive Rate")
            plt.xlabel("False Positive Rate")
            fig_file = save_dir / "ROC.png"
            plt.savefig(fig_file)
            plt.close()

            # F1 score curve
            x = [(i + 1) / 10 for i in range(10)]
            y = [f1_scores[xx].cpu().data.numpy() for xx in x]
            plt.style.use("ggplot")
            fig, ax = plt.subplots()
            plt.style.use("ggplot")
            # plt.ylim(0, 1.1)
            plt.plot(x, y, color="blue")
            plt.title(f"F1@0.5: {f1_scores[0.5]*100:.2f}")
            plt.ylabel("F1")
            plt.xlabel("threshold")
            fig_file = save_dir / "F1.png"
            plt.savefig(fig_file)
            plt.close()

            confmat = self.confmat(y_pred, labels)
            plt.figure(figsize=(19, 19.5))
            ax = plt.subplot()  # /np.sum(cm)
            sns.heatmap(confmat.cpu().data.numpy(), annot=True, ax=ax, fmt=".2%", cmap="Blues", annot_kws={"size": 11})

            # labels, title and ticks
            # x axis
            ax.set_xlabel("Predicted", fontsize=25)
            ax.xaxis.set_label_position("bottom")
            plt.xticks(rotation=45)
            ax.xaxis.set_ticklabels(class_names, fontsize=20)
            ax.xaxis.tick_bottom()
            # y axis
            ax.set_ylabel("True", fontsize=25)
            ax.yaxis.set_ticklabels(class_names, fontsize=20)
            plt.yticks(rotation=0)

            fig_file = save_dir / "confusion_matrix.png"
            plt.savefig(fig_file)
            plt.close()


    def configure_optimizers(self):
        param_list = [
            {
                "params": [self.net.prompt_learner.ctx],
                "lr": self.lr * self.prompt_learner_ratio,
                "name": "prompt_learner",
            },
            {
                "params": self.net.temporal_model.parameters(),
                "lr": self.lr * self.temporal_model_ratio,
                "name": "temporal_model",
            },
        ]
        return {"optimizer": self.optimizer(params=param_list)}
