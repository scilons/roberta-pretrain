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
    """
    Print all training parameters in a formatted way.

    Args:
        training_params: Dictionary containing training parameters
        model_config: Optional model configuration
    """
    print("\n" + "=" * 50)
    print(" " * 15 + "TRAINING PARAMETERS")
    print("=" * 50)

    # Optimizer params
    print("\nOptimizer Parameters:")
    print(f"  Learning Rate: {training_params.get('learning_rate', 'Not set')} (Recommended: 6e-4 for pre-training)")
    print(f"  Weight Decay: {training_params.get('weight_decay', 'Not set')} (Recommended: 0.01)")
    print(f"  Adam Epsilon: {training_params.get('adam_epsilon', 'Not set')} (Recommended: 1e-6)")
    print(f"  Adam Betas: {training_params.get('adam_betas', 'Not set')} (Recommended: [0.9, 0.98])")

    # Scheduler params
    print("\nScheduler Parameters:")
    print(f"  Warmup Ratio: {training_params.get('warmup_ratio', 'Not set')} (Recommended: 0.06)")
    print(f"  Scheduler Type: {training_params.get('scheduler_type', 'Not set')}")

    # Training setup
    print("\nTraining Setup:")
    print(f"  Batch Size: {training_params.get('batch_size', 'Not set')}")
    print(f"  Max Length: {training_params.get('max_length', 'Not set')}")
    print(f"  MLM Probability: {training_params.get('mlm_probability', 'Not set')}")
    print(f"  Epochs: {training_params.get('epochs', 'Not set')}")
    print(f"  Gradient Accumulation Steps: {training_params.get('gradient_accumulation_steps', 'Not set')}")

    # Model config if provided
    if model_config:
        print("\nModel Configuration:")
        for key, value in model_config.items():
            print(f"  {key}: {value}")

    print("=" * 50 + "\n")