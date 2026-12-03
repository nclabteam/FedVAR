"""Aggregation strategies used in the paper: FedAvg (main results) and FedAvgM, FedYogi,
FedMedian (Table 12). All use Flower's default hyperparameters."""

from typing import Callable, Dict

from flwr.server.strategy import FedAvg, FedAvgM, FedMedian, FedYogi, Strategy

_STRATEGIES: Dict[str, type] = {
    "fedavg": FedAvg,
    "fedavgm": FedAvgM,
    "fedyogi": FedYogi,
    "fedmedian": FedMedian,
}


def _fail_on_client_errors(base: type) -> type:
    """Stop the run if a client fails, instead of silently aggregating fewer clients."""

    class Strict(base):
        def aggregate_fit(self, server_round, results, failures):
            if failures:
                raise RuntimeError(
                    f"{len(failures)} client(s) failed in round {server_round}; "
                    "the client error is printed above (ClientAppException). Stopping the run."
                )
            return super().aggregate_fit(server_round, results, failures)

    Strict.__name__ = base.__name__
    return Strict


def build_strategy(name: str, **kwargs) -> Strategy:
    if name not in _STRATEGIES:
        raise ValueError(f"Unsupported strategy '{name}'; use one of {sorted(_STRATEGIES)}.")
    return _fail_on_client_errors(_STRATEGIES[name])(**kwargs)


def fit_config_fn(run_dir: str) -> Callable[[int], dict]:
    """Sent to every client each round: the shared run folder (prototypes) and the round number."""

    def fit_config(server_round: int) -> dict:
        return {"run-dir": run_dir, "server-round": server_round}

    return fit_config
