"""
Serverless Component Generation evaluation metrics.

Implements the code quality and similarity metrics of the LLM-ComponentGen study,
comparing a generated serverless function against the original implementation:

- SLOC                  (pygount)
- Cyclomatic complexity (radon)
- Cognitive complexity  (complexipy)
- Halstead volume       (radon)
- CodeBLEU              (codebleu, equal weights)

Test pass rates (``codebase_tests``, ``function_tests``) are not computed here.
The study obtained them by checking each generated function back into its host
repository and running that repository's suite, with and without human
intervention. Reproducing that means installing and executing four third-party
projects across three language toolchains on whichever machine runs the
evaluation, so it belongs in a sandboxed per-repository runner rather than in the
CLI. Until that runner exists, the rates are passed through from the predictions
file when a submission supplies them, and reported as None otherwise.
"""

import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# Metrics computed for the serverless task (order matters for reporting)
SERVERLESS_METRICS = [
    "codebase_tests",
    "function_tests",
    "sloc",
    "cyclomatic_complexity",
    "cognitive_complexity",
    "halstead_volume",
    "codebleu",
]

# Test pass rates come from the submission, not from this harness
TEST_METRICS = ["codebase_tests", "function_tests"]

# Complexity backends (radon, complexipy) parse Python only. The study measured
# JavaScript and TypeScript with separate Node tooling that is not part of this
# package, so those metrics are reported as None rather than approximated.
PYTHON_ONLY_METRICS = ["cyclomatic_complexity", "cognitive_complexity", "halstead_volume"]

# File suffix used when materializing a prediction for the path-based backends
LANGUAGE_SUFFIXES = {
    "python": ".py",
    "javascript": ".js",
    "typescript": ".ts",
}

# CodeBLEU ships no TypeScript grammar; the study's TS repository is scored with
# the JavaScript parser.
CODEBLEU_LANGUAGES = {
    "python": "python",
    "javascript": "javascript",
    "typescript": "javascript",
}


# =============================================================================
# Lazy Loading of Metric Libraries (avoid import overhead)
# =============================================================================

_METRICS_CACHE = {}


def _get_pygount():
    if "pygount" not in _METRICS_CACHE:
        try:
            from pygount import SourceAnalysis
            # pygount logs the detected language and encoding for every file it
            # reads, which would emit one line per instance during evaluation
            logging.getLogger("pygount").setLevel(logging.WARNING)
            _METRICS_CACHE["pygount"] = SourceAnalysis
        except ImportError:
            logger.warning("pygount not installed. Install with: pip install archbench[serverless]")
            _METRICS_CACHE["pygount"] = None
    return _METRICS_CACHE["pygount"]


def _get_radon():
    if "radon" not in _METRICS_CACHE:
        try:
            from radon.complexity import cc_visit
            from radon.metrics import h_visit
            _METRICS_CACHE["radon"] = {"cc_visit": cc_visit, "h_visit": h_visit}
        except ImportError:
            logger.warning("radon not installed. Install with: pip install archbench[serverless]")
            _METRICS_CACHE["radon"] = None
    return _METRICS_CACHE["radon"]


def _get_complexipy():
    if "complexipy" not in _METRICS_CACHE:
        try:
            from complexipy import file_complexity
            _METRICS_CACHE["complexipy"] = file_complexity
        except ImportError:
            logger.warning("complexipy not installed. Install with: pip install archbench[serverless]")
            _METRICS_CACHE["complexipy"] = None
    return _METRICS_CACHE["complexipy"]


def _get_codebleu():
    if "codebleu" not in _METRICS_CACHE:
        try:
            from codebleu import calc_codebleu
            _METRICS_CACHE["codebleu"] = calc_codebleu
        except ImportError:
            logger.warning("codebleu not installed. Install with: pip install archbench[serverless]")
            _METRICS_CACHE["codebleu"] = None
    return _METRICS_CACHE["codebleu"]


def _empty_metrics() -> Dict[str, Optional[float]]:
    return {metric: None for metric in SERVERLESS_METRICS}


# =============================================================================
# Individual Metrics
# =============================================================================

def compute_sloc(file_path: str) -> Optional[float]:
    """Count source lines of code, excluding comments and blanks."""
    source_analysis = _get_pygount()
    if source_analysis is None:
        return None

    try:
        return float(source_analysis.from_file(file_path, "pygount").code_count)
    except Exception as e:
        logger.warning(f"SLOC computation failed for {file_path}: {e}")
        return None


def compute_cyclomatic_complexity(code: str) -> Optional[float]:
    """Sum the cyclomatic complexity of every block in a Python source string."""
    radon = _get_radon()
    if radon is None:
        return None

    try:
        return float(sum(block.complexity for block in radon["cc_visit"](code)))
    except Exception as e:
        logger.warning(f"Cyclomatic complexity computation failed: {e}")
        return None


def compute_cognitive_complexity(file_path: str) -> Optional[float]:
    """Compute the cognitive complexity of a Python file."""
    file_complexity = _get_complexipy()
    if file_complexity is None:
        return None

    try:
        return float(file_complexity(file_path).complexity)
    except Exception as e:
        logger.warning(f"Cognitive complexity computation failed for {file_path}: {e}")
        return None


def compute_halstead_volume(code: str) -> Optional[float]:
    """Compute the total Halstead volume of a Python source string."""
    radon = _get_radon()
    if radon is None:
        return None

    try:
        return float(radon["h_visit"](code).total.volume)
    except Exception as e:
        logger.warning(f"Halstead volume computation failed: {e}")
        return None


def compute_codebleu(prediction: str, reference: str, language: str) -> Optional[float]:
    """
    Compute the CodeBLEU score of a generated function against the original.

    Uses equal weights across n-gram match, weighted n-gram match, syntax match
    and dataflow match, as in the reference implementation.
    """
    calc_codebleu = _get_codebleu()
    if calc_codebleu is None:
        return None

    codebleu_language = CODEBLEU_LANGUAGES.get(language)
    if codebleu_language is None:
        logger.warning(f"CodeBLEU does not support language '{language}'; skipping")
        return None

    try:
        result = calc_codebleu(
            [reference],
            [prediction],
            lang=codebleu_language,
            weights=(0.25, 0.25, 0.25, 0.25),
        )
        return float(result["codebleu"])
    except Exception as e:
        logger.warning(f"CodeBLEU computation failed: {e}")
        return None


# =============================================================================
# Serverless Metrics
# =============================================================================

def compute_serverless_metrics(
    prediction: str,
    reference: str,
    language: str,
    test_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Optional[float]]:
    """
    Compute metrics for a single generated serverless function.

    Args:
        prediction: The generated function source
        reference: The original function source
        language: Implementation language (python, javascript, typescript)
        test_results: Optional pass rates supplied by the submission, read from
            the ``codebase_tests`` and ``function_tests`` keys

    Returns:
        Dictionary of metric scores; entries are None when a metric does not
        apply to the language or its backend is not installed
    """
    metrics = _empty_metrics()

    # Test pass rates are carried through from the submission, since reproducing
    # them requires running the host repository's own suite.
    for metric in TEST_METRICS:
        value = (test_results or {}).get(metric)
        metrics[metric] = float(value) if value is not None else None

    if not prediction or not prediction.strip():
        logger.warning("Empty prediction; skipping code metrics")
        return metrics

    metrics["codebleu"] = compute_codebleu(prediction, reference, language)

    # pygount and complexipy read from disk, so the prediction is materialized
    # once with a language-appropriate suffix and shared by every backend.
    suffix = LANGUAGE_SUFFIXES.get(language, ".txt")
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_file = Path(temp_dir) / f"generated{suffix}"
        temp_file.write_text(prediction, encoding="utf-8")

        metrics["sloc"] = compute_sloc(str(temp_file))

        if language == "python":
            metrics["cyclomatic_complexity"] = compute_cyclomatic_complexity(prediction)
            metrics["cognitive_complexity"] = compute_cognitive_complexity(str(temp_file))
            metrics["halstead_volume"] = compute_halstead_volume(prediction)
        else:
            logger.debug(
                f"Complexity metrics {PYTHON_ONLY_METRICS} are Python-only; "
                f"skipped for language '{language}'"
            )

    return metrics


def compute_serverless_metrics_batch(
    predictions: List[str],
    references: List[str],
    languages: List[str],
    test_results: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, List[Optional[float]]]:
    """
    Compute metrics for a batch of generated serverless functions.

    Args:
        predictions: List of generated function sources
        references: List of original function sources
        languages: List of implementation languages
        test_results: Optional per-instance pass rates supplied by the submission

    Returns:
        Dictionary mapping metric names to lists of scores
    """
    n = len(predictions)
    assert len(references) == n, "Predictions and references must have same length"
    assert len(languages) == n, "Predictions and languages must have same length"

    results = {metric: [None] * n for metric in SERVERLESS_METRICS}

    for i in range(n):
        metrics = compute_serverless_metrics(
            prediction=predictions[i],
            reference=references[i],
            language=languages[i],
            test_results=test_results[i] if test_results else None,
        )
        for metric in SERVERLESS_METRICS:
            results[metric][i] = metrics.get(metric)

    return results
