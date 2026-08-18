"""
Serverless Component Generation dataset loading.

Loads the LLM-ComponentGen study data: for each serverless function under
generation, the host codebase README and summary and the function description
serve as inference inputs, while the original function source is the evaluation
reference.

The upstream artifact stores one directory per function:

    experiments/<project>/<functionN>/
        config.json               # language, chosen function, example paths
        codebase-summary.txt      # generated summary of the host codebase
        function-description.txt  # description of the function to generate
        ORIGINAL-<name>.<ext>     # reference implementation

Supported input formats:
- Directory: the ``experiments/`` tree described above (or the repository root).
- JSONL/JSON: one object per instance with the keys of ``ServerlessInstance``.
"""

import json
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import List, Dict, Any, Optional

from archbench.constants import (
    KEY_INSTANCE_ID,
    KEY_CODEBASE_README,
    KEY_CODEBASE_SUMMARY,
    KEY_FUNCTION_DESCRIPTION,
    KEY_REFERENCE_FUNCTION,
    KEY_LANGUAGE,
    KEY_FUNCTION_NAME,
    KEY_EXAMPLES,
    ServerlessInstance,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# Source artifact for the ICSA'25 serverless component generation study
ARCHIVE_URL = "https://codeload.github.com/Meghanatedla/LLM-ComponentGen/zip/refs/heads/main"
ARCHIVE_ROOT = "LLM-ComponentGen-main"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "archbench" / "serverless"

# File names inside each function directory
FILE_CONFIG = "config.json"
FILE_CODEBASE_SUMMARY = "codebase-summary.txt"
FILE_FUNCTION_DESCRIPTION = "function-description.txt"
FILE_README = "README.md"
ORIGINAL_PREFIX = "ORIGINAL-"

# The study records languages as short tags; normalize them for the metric backends
LANGUAGE_ALIASES = {
    "py": "python",
    "python": "python",
    "js": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
}


def normalize_language(language: str) -> str:
    """Map a dataset language tag (``TS``, ``JS``, ``python``) to a canonical name."""
    return LANGUAGE_ALIASES.get((language or "").strip().lower(), (language or "").strip().lower())


def make_instance_id(project: str, function_dir: str) -> str:
    """Build a filesystem-safe instance id, e.g. ``StackJanitor_function1``."""
    return f"{project}_{function_dir}".replace("/", "_").replace("\\", "_").rstrip("_")


def _read_text(path: Path) -> str:
    """Read a UTF-8 text file, returning an empty string when it is absent."""
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _find_reference_function(function_dir: Path) -> tuple:
    """
    Locate the ``ORIGINAL-<name>`` reference implementation in a function directory.

    Returns:
        Tuple of (function name, source code). Both are empty when no reference exists.
    """
    for candidate in sorted(function_dir.iterdir()):
        if candidate.is_file() and candidate.name.startswith(ORIGINAL_PREFIX):
            return candidate.name[len(ORIGINAL_PREFIX):], _read_text(candidate)
    return "", ""


def _load_examples(config: Dict[str, Any], experiments_dir: Path) -> List[Dict[str, str]]:
    """
    Load the few-shot example pairs referenced by a function's config.

    The study pairs each example description with the corresponding original
    function code; entries with either half missing are skipped, which is how
    single-function projects end up with no examples.
    """
    examples = []
    for i in (1, 2):
        description_path = config.get(f"example_function_description{i}", "")
        code_path = config.get(f"example_function_code{i}", "")
        if not description_path or not code_path:
            continue

        description = _read_text(experiments_dir / description_path)
        code = _read_text(experiments_dir / code_path)
        if description and code:
            examples.append({"description": description, "code": code})

    return examples


def _load_function_dir(
    function_dir: Path,
    project_dir: Path,
    experiments_dir: Path,
) -> Optional[ServerlessInstance]:
    """Build one instance from a ``<project>/<functionN>/`` directory, or None if incomplete."""
    config_path = function_dir / FILE_CONFIG
    if not config_path.is_file():
        return None

    try:
        config = json.loads(_read_text(config_path))
    except json.JSONDecodeError as e:
        logger.warning(f"Skipping {function_dir}: could not parse config.json ({e})")
        return None

    function_description = _read_text(function_dir / FILE_FUNCTION_DESCRIPTION)
    function_name, reference_function = _find_reference_function(function_dir)

    if not function_description or not reference_function:
        logger.warning(f"Skipping {function_dir}: missing function description or reference")
        return None

    return {
        KEY_INSTANCE_ID: make_instance_id(project_dir.name, function_dir.name),
        KEY_CODEBASE_README: _read_text(project_dir / FILE_README),
        KEY_CODEBASE_SUMMARY: _read_text(function_dir / FILE_CODEBASE_SUMMARY),
        KEY_FUNCTION_DESCRIPTION: function_description,
        KEY_REFERENCE_FUNCTION: reference_function,
        KEY_LANGUAGE: normalize_language(config.get("language", "")),
        KEY_FUNCTION_NAME: config.get("chosen_function", function_name),
        KEY_EXAMPLES: _load_examples(config, experiments_dir),
    }


def load_from_experiments(experiments_dir: str) -> List[ServerlessInstance]:
    """
    Load serverless instances from the study's ``experiments/`` tree.

    Every ``<project>/<functionN>/`` directory holding a ``config.json`` becomes
    one instance; helper scripts and shared directories are ignored.
    """
    root = Path(experiments_dir)
    instances = []

    for project_dir in sorted(root.iterdir()):
        if not project_dir.is_dir():
            continue
        for function_dir in sorted(project_dir.iterdir()):
            if not function_dir.is_dir() or not function_dir.name.startswith("function"):
                continue
            instance = _load_function_dir(function_dir, project_dir, root)
            if instance is not None:
                instances.append(instance)

    logger.info(f"Loaded {len(instances)} serverless instances from {experiments_dir}")
    return instances


def resolve_experiments_dir(dataset_path: str) -> Path:
    """
    Resolve a user-supplied directory to the ``experiments/`` tree.

    Accepts either the tree itself or a repository root that contains it.
    """
    path = Path(dataset_path)
    nested = path / "experiments"
    return nested if nested.is_dir() else path


def download_from_github(
    output_dir: Optional[str] = None,
    force: bool = False,
) -> str:
    """
    Download the serverless component generation artifact from GitHub.

    Args:
        output_dir: Directory to extract into (default: ~/.cache/archbench/serverless/)
        force: Force re-download even if the dataset is already cached

    Returns:
        Path to the extracted ``experiments/`` directory
    """
    if output_dir is None:
        output_dir = DEFAULT_CACHE_DIR
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir = output_dir / "experiments"

    if experiments_dir.is_dir() and not force:
        logger.info(f"Using cached dataset: {experiments_dir}")
        return str(experiments_dir)

    logger.info("Downloading serverless dataset from GitHub...")
    logger.info(f"URL: {ARCHIVE_URL}")

    archive_file = output_dir / "LLM-ComponentGen.zip"
    try:
        with urllib.request.urlopen(ARCHIVE_URL) as response:
            with open(archive_file, "wb") as out_file:
                shutil.copyfileobj(response, out_file)

        # The archive nests everything under a single top-level directory; lift the
        # experiments tree out of it so the cache layout stays stable across refs.
        with zipfile.ZipFile(archive_file) as archive:
            archive.extractall(output_dir)

        extracted = output_dir / ARCHIVE_ROOT / "experiments"
        if not extracted.is_dir():
            raise FileNotFoundError(f"Archive did not contain {ARCHIVE_ROOT}/experiments")

        if experiments_dir.is_dir():
            shutil.rmtree(experiments_dir)
        shutil.move(str(extracted), str(experiments_dir))
        shutil.rmtree(output_dir / ARCHIVE_ROOT, ignore_errors=True)

        logger.info(f"Downloaded to: {experiments_dir}")
        return str(experiments_dir)
    except Exception as e:
        logger.error(f"Failed to download from GitHub: {e}")
        raise
    finally:
        archive_file.unlink(missing_ok=True)


def load_dataset(
    dataset_path: Optional[str] = None,
    instance_ids: Optional[List[str]] = None,
    download_if_missing: bool = True,
) -> List[Dict[str, Any]]:
    """
    Load the serverless component generation dataset.

    Args:
        dataset_path: Path to the ``experiments/`` directory (or a repository root
            containing it), or to a JSONL/JSON file of instances. If None, the
            dataset is downloaded from GitHub.
        instance_ids: Optional filter for specific instances
        download_if_missing: If True and dataset_path is None, download from GitHub

    Returns:
        List of dataset instances
    """
    if dataset_path is None:
        if not download_if_missing:
            raise ValueError("Please provide a local dataset_path or enable download_if_missing")
        logger.info("No dataset path provided, downloading from GitHub...")
        dataset_path = download_from_github()

    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    if path.is_dir():
        dataset = load_from_experiments(str(resolve_experiments_dir(str(path))))
    elif path.suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            dataset = [json.loads(line) for line in f if line.strip()]
    elif path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        dataset = list(data.values()) if isinstance(data, dict) else data
    else:
        raise ValueError(
            f"Unsupported file format: {path.suffix}. "
            "Use a directory of experiments, .jsonl, or .json"
        )

    # Filter by instance IDs if provided
    if instance_ids:
        instance_id_set = set(instance_ids)
        dataset = [d for d in dataset if d[KEY_INSTANCE_ID] in instance_id_set]

        found_ids = {d[KEY_INSTANCE_ID] for d in dataset}
        missing_ids = instance_id_set - found_ids
        if missing_ids:
            logger.warning(f"Missing {len(missing_ids)} instance IDs: {missing_ids}")

    return dataset


def extract_prediction(raw_output: str) -> str:
    """
    Extract the generated function source from a raw model response.

    The generation prompt asks for code only, but models still wrap the answer in
    markdown fences; the opening fence carries a language tag that is dropped
    along with the closing fence.
    """
    if not raw_output:
        return ""

    text = raw_output.strip()

    if text.startswith("```"):
        lines = text.split("\n")
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    return text.strip()
