import json
import os.path
import tomllib
from argparse import ArgumentParser
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from logging import Logger
from typing import Any, cast

from roberta_pretrain.train import Phi3Trainer, RobertaTrainer
from roberta_pretrain.utils import get_logger


@dataclass(frozen=True)
class Config:
    seed: int
    dataset_dirs: list[str]
    checkpoint_dir: str
    model_dir: str
    tokenizer_name: str
    params: Mapping[str, Any]
    masking_prob: float
    resume: bool
    is_phi3: bool = False
    metric_filename: str = "metrics.json"
    wandb_project: str | None = None
    wandb_entity: str | None = None

    def pretty(self) -> str:
        content = json.dumps(asdict(self), indent=2)
        return f"The current configuration is \n{content}"

    @property
    def model_params(self) -> Mapping[str, Any]:
        return cast(Mapping[str, Any], self.params["model"])

    @property
    def training_params(self) -> Mapping[str, Any]:
        return cast(Mapping[str, Any], self.params["training"])

    @property
    def metric_file(self) -> str:
        return os.path.join(self.checkpoint_dir, self.metric_filename)


def parse_args(logger: Logger) -> Config:
    parser = ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, help="a random seed")
    parser.add_argument(
        "--config", type=str, required=True, help="a file path to a config file"
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="a tokenizer name or a path to a tokenizer",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        nargs="+",
        required=True,
        help="a list of directory paths to a tokenized dataset",
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="a checkpoint directory path"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="a directory path to save a pre-trained model",
    )
    parser.add_argument(
        "--masking-prob",
        type=float,
        default=0.15,
        help="the probability for masking tokens",
    )
    parser.add_argument(
        "--resume",
        default=False,
        action="store_true",
        help="Whether to resume from the checkpoint",
    )
    parser.add_argument(
        "--is-phi3",
        default=False,
        action="store_true",
        help="Use Phi3 model",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="Weights & Biases project name (enables W&B logging)",
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        default=None,
        help="Weights & Biases entity/team name",
    )

    args = parser.parse_args()

    logger.info(
        "The given command-line arguments are\n" + json.dumps(vars(args), indent=2)
    )

    with open(args.config, "rb") as f:
        params = tomllib.load(f)

    return Config(
        seed=args.seed,
        tokenizer_name=args.tokenizer,
        dataset_dirs=args.datasets,
        checkpoint_dir=args.checkpoint,
        model_dir=args.output,
        params=params,
        masking_prob=args.masking_prob,
        resume=args.resume,
        is_phi3=args.is_phi3,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )


def run(config: Config, logger: Logger) -> None:
    logger.info(config.pretty())

    report_to = "wandb" if config.wandb_project else "none"

    trainer: RobertaTrainer | Phi3Trainer
    if not config.is_phi3:
        trainer = RobertaTrainer(
            seed=config.seed,
            dataset_dirs=config.dataset_dirs,
            tokenizer_name=config.tokenizer_name,
            model_params=config.model_params,
            training_params=config.training_params,
            model_dir=config.model_dir,
            checkpoint_dir=config.checkpoint_dir,
            masking_prob=config.masking_prob,
            metrics_file=config.metric_file,
            resume=config.resume,
            report_to=report_to,
            logger=logger,
        )
    else:
        trainer = Phi3Trainer(
            seed=config.seed,
            dataset_dirs=config.dataset_dirs,
            tokenizer_name=config.tokenizer_name,
            model_params=config.model_params,
            training_params=config.training_params,
            model_dir=config.model_dir,
            checkpoint_dir=config.checkpoint_dir,
            masking_prob=config.masking_prob,
            metrics_file=config.metric_file,
            resume=config.resume,
            report_to=report_to,
            logger=logger,
        )
    trainer.run()


if __name__ == "__main__":
    logger = get_logger()
    config = parse_args(logger)

    if config.wandb_project:
        import wandb

        wandb.init(
            entity=config.wandb_entity,
            project=config.wandb_project,
            config=config,
        )

    run(config, logger)
