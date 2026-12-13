# Python
from pathlib import Path
import json

# Logging
from alutils import get_logger
logger = get_logger(__name__)

# Root folder
ROOT_FOLDER = Path(__file__).parent.parent.parent

# Default folders
OUT_FOLDER = ROOT_FOLDER / "out"
LOG_FOLDER = ROOT_FOLDER / "log"

def validate_and_load_path(cfg: dict, folder: str, default: Path) -> Path:
    """
    Validate and load a folder path from a configuration dictionary.

    If `folder` is not present in `cfg`, return `default`. Relative paths are
    resolved relative to `ROOT_FOLDER`.

    Args:
        cfg: `dict` configuration dictionary.
        folder: `str` key of the folder path in `cfg`.
        default: `Path` default path.

    Returns:
        path: `Path` configured path or `default` if the key is not present.
    """

    if folder not in cfg:
        logger.warning(
            f"The key `{folder}` not found in config. Using default {default}."
        )
        return default

    path = Path(cfg[folder])

    if not path.is_absolute():
        path = ROOT_FOLDER / path

    if not path.parent.is_dir():
        logger.error(
            f"The parent folder of `{path}` for the `{folder}` specified "
            f"in config does not exist or is not a directory."
        )
        raise FileExistsError(
            f"The parent folder of `{path}` for the `{folder}` specified "
            f"in config does not exist or is not a directory."
        )

    return path

# Load config file
CONFIG_FOLDER = ROOT_FOLDER / "config"
CONFIG_FILE = CONFIG_FOLDER / "config.json"
if not CONFIG_FILE.exists():
    logger.error(
        f"Config file `{CONFIG_FILE}` not found. Using the default directories."
    )
else:
    cfg = json.load(open(CONFIG_FILE))
    OUT_FOLDER = validate_and_load_path(cfg, "out_folder", OUT_FOLDER)
    LOG_FOLDER = validate_and_load_path(cfg, "log_folder", LOG_FOLDER)

# Make directories if necessary
for folder in [OUT_FOLDER, LOG_FOLDER]:
    if not folder.exists():
        folder.mkdir(exist_ok=True)
        logger.warning(f"Created folder `{folder}`.")
