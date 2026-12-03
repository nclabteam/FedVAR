"""FedVAR ServerApp: computes the global normality prototype once, then runs federated
training with centralized evaluation on the test split after every round."""

import logging
from typing import List, Tuple

from flwr.common import Context, Metrics, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from pytorch_lightning import Trainer

from fedvar import paths
from fedvar.prototype import compute_prototypes, load_prototype
from fedvar.strategy import build_strategy, fit_config_fn
from fedvar.task import (
    build_datamodule,
    build_model,
    get_config,
    get_weights,
    make_run_dir,
    save_run_config,
    set_seed,
    set_weights,
    trainer_kwargs,
    validate_run_config,
)

logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)
log = logging.getLogger(__name__)


def get_evaluate_fn(run_config, run_dir):
    """Centralized evaluation on the server's test split, with the global prototype m_g.

    For cross-domain runs (test-dataset != dataset) the network trained on the source
    dataset is evaluated on the target dataset's test split and label set.
    """
    dataset = run_config["dataset"]
    test_dataset = run_config["test-dataset"] or dataset
    cross_domain = test_dataset != dataset
    train_cfg = get_config(dataset)
    test_cfg = get_config(test_dataset)
    features_root = paths.features_dir(run_config, test_cfg)
    # The scheme's own test split (unseen_class) applies only to its own dataset
    test_dir = paths.test_dir(run_config, test_dataset, None if cross_domain else run_config["partition-scheme"])
    ncentroid = load_prototype(run_dir, "global")
    num_rounds = int(run_config["num-server-rounds"])

    def evaluate(server_round: int, parameters, config):
        model = build_model(train_cfg, test_cfg, run_config["shared-context"], output_dir=str(run_dir))
        set_weights(model, parameters, skip_shape_mismatch=cross_domain)
        model.set_prototype(ncentroid)
        model.set_round(int(server_round), num_rounds)

        datamodule = build_datamodule(test_cfg, features_root, test_dir=test_dir)
        Trainer(**trainer_kwargs()).test(model=model, datamodule=datamodule, verbose=False)
        return 0.0, {}

    return evaluate


def weighted_train_loss(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    examples = sum(n for n, _ in metrics)
    return {"train_loss": sum(n * m["train_loss"] for n, m in metrics) / examples}


def check_server_data(run_config) -> None:
    """Fail early, with one message, if partitions or features are missing."""
    dataset = run_config["dataset"]
    scheme = run_config["partition-scheme"]
    test_dataset = run_config["test-dataset"] or dataset
    cross_domain = test_dataset != dataset

    clients = paths.client_dirs(run_config, dataset, scheme)
    lists = [c / name for c in clients for name in (paths.NORMAL_LIST, paths.ABNORMAL_LIST)]
    paths.check_features(paths.features_dir(run_config, get_config(dataset)), lists)

    test_dir = paths.test_dir(run_config, test_dataset, None if cross_domain else scheme)
    paths.check_features(
        paths.features_dir(run_config, get_config(test_dataset)),
        [test_dir / paths.TEST_LIST],
        [test_dir / paths.TEMPORAL_TEST_LIST],
    )


def server_fn(context: Context):
    rc = context.run_config
    validate_run_config(rc)
    set_seed(int(rc["seed"]))
    check_server_data(rc)

    run_dir = make_run_dir(rc)
    dataset = rc["dataset"]
    cfg = get_config(dataset)
    client_dirs = paths.client_dirs(rc, dataset, rc["partition-scheme"])

    # Paper Sec. 4.2: the global normality prototype m_g is aggregated from the clients'
    # local prototypes once, before the first round, and stays fixed afterwards.
    stats = compute_prototypes(client_dirs, paths.features_dir(rc, cfg), run_dir)
    save_run_config(run_dir, rc, {"num_clients": len(client_dirs), **stats})
    log.info("Run folder: %s", run_dir)

    initial = build_model(cfg, cfg, rc["shared-context"])
    strategy = build_strategy(
        rc["strategy"],
        fraction_fit=float(rc["fraction-fit"]),
        fraction_evaluate=0.0,  # evaluation is centralized on the server
        initial_parameters=ndarrays_to_parameters(get_weights(initial)),
        evaluate_fn=get_evaluate_fn(rc, run_dir),
        on_fit_config_fn=fit_config_fn(str(run_dir)),
        fit_metrics_aggregation_fn=weighted_train_loss,
    )
    return ServerAppComponents(strategy=strategy, config=ServerConfig(num_rounds=int(rc["num-server-rounds"])))


app = ServerApp(server_fn=server_fn)
