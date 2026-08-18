"""
Serverless Component Generation prompt templates.

The three templates are copied verbatim from the LLM-ComponentGen artifact
(``experiments/prompt-templates/function-generation-prompt-template/``) so that
runs stay comparable with the published results:

- type 1 (``readme``):    the raw codebase README as context
- type 2 (``zero_shot``): a generated codebase summary as context
- type 3 (``few_shot``):  the summary plus two worked example functions

Type 2 is the default because it is the setting the study reports throughout;
type 3 needs example functions, which only multi-function projects have.
"""

from typing import Dict, List


# =============================================================================
# Prompt Templates (verbatim from the LLM-ComponentGen artifact)
# =============================================================================

TYPE1_TEMPLATE = """You are a computer scientist specializing in serverless computing (especially FaaS).
You are working with a FaaS codebase whose README is as follows:

{codebase_readme}

Your task is to add a new function to this codebase.
The function should have the following functionality:

{function_description}

Please generate the complete code for this function, ensuring it integrates seamlessly with the existing system.
The code should follow best practices for serverless development, and it must be in accordance with the current architecture of the system.
Note that no human will evaluate the code you generate; your code will be deployed directly to the system.
Ensure that you do not provide anything except the code. Include any relevant information in comments.
If you lack any information to write the complete code, mention this in a comment and make a reasonable assumption from the context and your knowledge."""


TYPE2_TEMPLATE = """You are a computer scientist specializing in serverless computing (especially FaaS).
You are working with a FaaS codebase whose description is as follows:

{codebase_summary}

Your task is to add a new function to this codebase.
The function should have the following functionality:

{function_description}

Please generate the complete code for this function, ensuring it integrates seamlessly with the existing system.
The code should follow best practices for serverless development, and it must be in accordance with the current architecture of the system.
Note that no human will evaluate the code you generate; your code will be deployed directly to the system.
Ensure that you do not provide anything except the code. Include any relevant information in comments.
If you lack any information to write the complete code, mention this in a comment and make a reasonable assumption from the context and your knowledge."""


TYPE3_TEMPLATE = """You are a computer scientist specializing in serverless computing (especially FaaS).
You are working with a FaaS codebase whose description is as follows:

{codebase_summary}

Your task is to add a new function to this codebase. I will provide you with a description of a function to be added and you will generate the corresponding function. Note that a single serverless function can consist of many files. If the description directs you to create multiple files, you will do so, and will output the path to where the file is to be saved followed by the entire code for the file.
Here are some examples.

----START OF EXAMPLES----
Description: {example_function_description_1}
Function_code:
```
{example_function_code_1}
```

Description: {example_function_description_2}
Function_code:
```
{example_function_code_2}
```

----END OF EXAMPLES----

The function you generate should have the following functionality:

Description: {function_description}

Please generate the complete code for this function, ensuring it integrates seamlessly with the existing system.
The code should follow best practices for serverless development, and it must be in accordance with the current architecture of the system.
Note that no human will evaluate the code you generate; your code will be deployed directly to the system.
Ensure that you do not provide anything except the code. Include any relevant information in comments.
If you lack any information to write the complete code, mention this in a comment and make a reasonable assumption from the context and your knowledge."""


# Maps the archbench prompt style onto the study's prompt type
PROMPT_STYLE_TO_TYPE = {
    "readme": "type1",
    "zero_shot": "type2",
    "few_shot": "type3",
}


# =============================================================================
# Prompt Creation Functions
# =============================================================================

def create_prompt(
    function_description: str,
    codebase_readme: str = "",
    codebase_summary: str = "",
    examples: List[Dict[str, str]] = None,
    prompt_style: str = "zero_shot",
) -> str:
    """
    Build the function generation prompt for a serverless instance.

    Args:
        function_description: Description of the function to generate
        codebase_readme: Raw README of the host codebase (type 1)
        codebase_summary: Generated summary of the host codebase (type 2 and 3)
        examples: Few-shot example functions as {description, code} pairs (type 3)
        prompt_style: "readme" (type 1), "zero_shot" (type 2), or "few_shot" (type 3)

    Returns:
        The formatted prompt string
    """
    examples = examples or []

    if prompt_style == "readme":
        return TYPE1_TEMPLATE.format(
            codebase_readme=codebase_readme,
            function_description=function_description,
        )

    # Type 3 needs two worked examples; projects with a single function have none,
    # so those instances fall back to the type 2 prompt rather than an empty block.
    if prompt_style == "few_shot" and len(examples) >= 2:
        return TYPE3_TEMPLATE.format(
            codebase_summary=codebase_summary,
            example_function_description_1=examples[0]["description"],
            example_function_code_1=examples[0]["code"],
            example_function_description_2=examples[1]["description"],
            example_function_code_2=examples[1]["code"],
            function_description=function_description,
        )

    return TYPE2_TEMPLATE.format(
        codebase_summary=codebase_summary,
        function_description=function_description,
    )


def create_chat_messages(
    function_description: str,
    codebase_readme: str = "",
    codebase_summary: str = "",
    examples: List[Dict[str, str]] = None,
    prompt_style: str = "zero_shot",
) -> List[Dict[str, str]]:
    """
    Create a chat-formatted prompt for serverless function generation.

    The study issues the whole template as a single instruction, so it is sent as
    one user message rather than being split into system and user turns.

    Args:
        function_description: Description of the function to generate
        codebase_readme: Raw README of the host codebase (type 1)
        codebase_summary: Generated summary of the host codebase (type 2 and 3)
        examples: Few-shot example functions as {description, code} pairs (type 3)
        prompt_style: "readme" (type 1), "zero_shot" (type 2), or "few_shot" (type 3)

    Returns:
        List of message dictionaries for chat completion APIs
    """
    prompt = create_prompt(
        function_description=function_description,
        codebase_readme=codebase_readme,
        codebase_summary=codebase_summary,
        examples=examples,
        prompt_style=prompt_style,
    )

    return [{"role": "user", "content": prompt}]
