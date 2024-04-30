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
