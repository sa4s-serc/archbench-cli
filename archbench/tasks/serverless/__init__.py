"""
Serverless Component Generation task module.

Based on the LLM-ComponentGen study: generate a serverless (FaaS) function from a
codebase summary and a function description, and evaluate it against the original
implementation using code quality metrics and CodeBLEU.
"""

from archbench.tasks.serverless import dataset, prompts, grading

__all__ = ["dataset", "prompts", "grading"]
