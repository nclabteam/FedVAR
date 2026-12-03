"""FedVAR ClientApp: local training on one client's partition, re-centred on the normality prototype."""

import logging

from flwr.client import ClientApp, NumPyClient
from flwr.common import Context
from pytorch_lightning import Trainer

from fedvar import paths
from fedvar.prototype import load_prototype
from fedvar.task import (
    build_datamodule,
    build_model,
    get_config,
    get_weights,
    set_seed,
    set_weights,
    trainer_kwargs,
)

logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)


class FlowerClient(NumPyClient):
    def __init__(self, run_config, partition_id: int):
        self.rc = run_config
        self.partition_id = partition_id
        self.cfg = get_config(run_config["dataset"])
        self.train_dir = paths.client_dir(run_config, run_config["dataset"], run_config["partition-scheme"], partition_id)

    def fit(self, parameters, config):
        # Different, reproducible randomness for every (seed, round, client)
        set_seed(int(self.rc["seed"]) + 1000 * int(config["server-round"]) + self.partition_id)

        model = build_model(self.cfg, self.cfg, self.rc["shared-context"])
        set_weights(model, parameters)
        # "global": the shared m_g (FedVAR). "local": the client's own m_i (ablation, Table 9).
        model.set_prototype(load_prototype(config["run-dir"], self.rc["prototype"], self.partition_id))

        datamodule = build_datamodule(self.cfg, paths.features_dir(self.rc, self.cfg), train_dir=self.train_dir)
        trainer = Trainer(min_epochs=1, max_epochs=int(self.rc["local-epochs"]), **trainer_kwargs())
        trainer.fit(model=model, datamodule=datamodule)

        return get_weights(model), datamodule.num_train_samples(), {"train_loss": float(model.get_train_loss())}

    def evaluate(self, parameters, config):
        # Evaluation is centralized on the server (all clients share one test split).
        return 0.0, 0, {}


def check_num_partitions(run_config, num_partitions: int) -> None:
    """The simulation's number of SuperNodes must equal the number of client_<i> folders."""
    dataset, scheme = run_config["dataset"], run_config["partition-scheme"]
    expected = len(paths.client_dirs(run_config, dataset, scheme))
    if num_partitions != expected:
        raise ValueError(
            f"num-supernodes is {num_partitions}, but partition '{dataset}/{scheme}' has {expected} clients "
            f"({paths.scheme_dir(run_config, dataset, scheme)}). Run with the matching federation "
            f"(e.g. `flwr run . <federation>`, see README.md) or add "
            f"--federation-config \"options.num-supernodes={expected}\"."
        )


def client_fn(context: Context):
    check_num_partitions(context.run_config, int(context.node_config["num-partitions"]))
    return FlowerClient(context.run_config, int(context.node_config["partition-id"])).to_client()


app = ClientApp(client_fn=client_fn)
