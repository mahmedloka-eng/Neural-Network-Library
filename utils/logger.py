import logging
from datetime import datetime
from pathlib import Path


def setup_logger(log_dir, console_level="INFO", name="pipeline"):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"run_{stamp}.log"

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    console = logging.StreamHandler()
    console.setLevel(getattr(logging, console_level))
    console.setFormatter(fmt)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()           
    root.addHandler(console)
    root.addHandler(file_handler)

    logger = logging.getLogger(name)
    logger.info("log file: %s", log_path)
    return logger

