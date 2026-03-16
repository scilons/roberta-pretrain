from logging import INFO, Formatter, Logger, StreamHandler, getLogger


def get_logger(name: str = "roberta-pretrain") -> Logger:
    formatter = Formatter(
        "%(asctime)s | %(name)s | %(pathname)s:%(lineno)d | %(message)s"
    )

    handler = StreamHandler()
    handler.setFormatter(formatter)

    logger = getLogger(name)
    logger.addHandler(handler)
    logger.setLevel(INFO)

    return logger


def print_training_params(training_params, model_config=None):
    """Print training parameters with clear indication of which values are being used."""
    print("\n=== Training Configuration ===")

    # Print model configuration if available
    if model_config:
        print("\nModel Configuration:")
        for key, value in model_config.items():
            print(f"  {key}: {value}")

    print("\nTraining Parameters:")
    for key, value in training_params.items():
        print(f"  {key}: {value}")

    # Highlight optimizer settings that are actually used
    print("\nOptimizer Settings (values actually used):")
    print(f"  Learning rate: {training_params.get('learning_rate', 5e-5)}")
    print(f"  Weight decay: {training_params.get('weight_decay', 0.1)}")

    # Explicitly show which beta parameters are used
    adam_betas = training_params.get("adam_betas", (0.9, 0.98))
    print(f"  Adam betas: {adam_betas} ← This tuple is used by optimizer")

    # Highlight potential conflicts
    if "adam_beta1" in training_params or "adam_beta2" in training_params:
        print("  Note: Individual adam_beta1/adam_beta2 values are NOT used by the optimizer")
        print(f"    adam_beta1 = {training_params.get('adam_beta1', 'not set')} (unused)")
        print(f"    adam_beta2 = {training_params.get('adam_beta2', 'not set')} (unused)")

    print(f"  Adam epsilon: {training_params.get('adam_epsilon', 1e-8)}")
    print("\n===============================\n")