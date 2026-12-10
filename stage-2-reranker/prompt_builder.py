"""Prompt construction for Qwen3-VL-Reranker-2B and Qwen3-VL-2B-Instruct.

Key design features:
1. Prefix-Cache-Friendly ordering:
   [System] -> [Query Reference Image(s)] -> [Modification Instruction] -> [Candidate Image]
   Putting reference image(s) FIRST maximizes KV-cache sharing across:
   - All 50 candidates of the same query (100% cache hit on Query Image(s) + Instruction)
   - All 6 paraphrases sharing the same reference image(s) (cache hit on vision tokens).
2. Explicit <img1>/<img2> grounding for Multi-Image queries:
   100% (895/895) of PinPoint multi-image queries reference `<img1>` and `<img2>` in the
   instruction text. We explicitly bind Image 1 to `<img1>` and Image 2 to `<img2>`.
3. Explicit hard-negative / negation awareness in the task instruction.
"""

from __future__ import annotations

from typing import Any

# Official Qwen3-VL-Reranker system prompt (matches qwen3_vl_reranker.jinja)
QWEN3_RERANKER_SYSTEM_PROMPT: str = (
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
    'Note that the answer can only be "yes" or "no".'
)

CIR_RERANKER_TASK_INSTRUCT: str = (
    "Given one or two reference image(s) and a natural-language modification instruction, "
    "determine whether the candidate image accurately satisfies the requested change while "
    "preserving unspecified attributes from the reference image(s). "
    "For two-image queries referencing <img1> and <img2>, verify that attributes are taken "
    "from the exact referenced image. Reject candidates that violate explicit exclusions or negations."
)

CIR_INSTRUCT_SYSTEM_PROMPT: str = (
    "You are a precise composed image retrieval judge. "
    'Answer strictly with "yes" or "no" only.'
)

# Inverse (constraint-violation) phrasing used by the H2 hard-negative pass.
# Answering "yes" here means the candidate breaks the instruction, i.e. p_yes == P_violate.
VIOLATION_INSTRUCT: str = (
    "Given one or two reference image(s) and a natural-language modification instruction, "
    "determine whether the candidate image VIOLATES the requested modification, performs the "
    "wrong attribute swap, or contains an explicitly excluded element. "
    'Answer "yes" if the candidate violates the instruction, otherwise answer "no".'
)

VIOLATION_QUESTION: str = (
    "Does the candidate image VIOLATE any requested modification, attribute swap, or explicit "
    "exclusion in the instruction?"
)


def _image_block(image_ref: Any) -> dict[str, Any]:
    """Build a HuggingFace / vLLM compatible multimodal image content block."""
    return {"type": "image", "image": image_ref}


def build_reranker_messages(
    query_images: list[Any],
    instruction: str,
    candidate_image: Any,
    model_mode: str = "reranker",
    instruct_override: str | None = None,
) -> list[dict[str, Any]]:
    """Build chat messages for a single (query, candidate) pair.

    Parameters
    ----------
    query_images:
        1 or 2 PIL Images (or local file paths / file:// URIs).
        For 2-image queries, query_images[0] corresponds to `<img1>` and
        query_images[1] corresponds to `<img2>`.
    instruction:
        Natural language modification text (may contain `<img1>` / `<img2>`).
    candidate_image:
        Single candidate PIL Image (or local file path / file:// URI).
    model_mode:
        - ``"reranker"``: Official Qwen3-VL-Reranker format (`<Instruct>`, `<Query>`, `<Document>`).
        - ``"instruct"``: PinPoint paper Eq.(3)-(4) style yes/no prompt for Qwen3-VL-2B-Instruct.
    instruct_override:
        Optional replacement for the task instruction / yes-no question. Passing
        :data:`VIOLATION_INSTRUCT` turns the same scorer into a constraint-violation probe
        (``P(yes) == P_violate``) without changing the default Stage 2 behaviour.
    """
    if not query_images:
        raise ValueError("At least one query reference image is required.")

    is_multi = len(query_images) >= 2
    inst_clean = str(instruction).strip()
    task_instruct = str(instruct_override).strip() if instruct_override else CIR_RERANKER_TASK_INSTRUCT
    judge_question = str(instruct_override).strip() if instruct_override else None

    if model_mode == "reranker":
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": f"<Instruct>: {task_instruct}\n<Query>: "}
        ]
        if is_multi:
            user_content.append({"type": "text", "text": "Reference <img1>:"})
            user_content.append(_image_block(query_images[0]))
            user_content.append({"type": "text", "text": "\nReference <img2>:"})
            user_content.append(_image_block(query_images[1]))
            user_content.append({"type": "text", "text": f"\nModification instruction: {inst_clean}"})
        else:
            user_content.append(_image_block(query_images[0]))
            user_content.append({"type": "text", "text": f"\nModification instruction: {inst_clean}"})

        user_content.append({"type": "text", "text": "\n<Document>: "})
        user_content.append(_image_block(candidate_image))

        return [
            {"role": "system", "content": [{"type": "text", "text": QWEN3_RERANKER_SYSTEM_PROMPT}]},
            {"role": "user", "content": user_content},
        ]

    # "instruct" mode: PinPoint CVPR 2026 Section 4.2.3 adapted with explicit <img1>/<img2>
    question = judge_question or (
        "is the following candidate image relevant and faithful to all constraints "
        "(including any exclusions)?"
    )
    user_content = []
    if is_multi:
        user_content.append({"type": "text", "text": "Reference image <img1>:"})
        user_content.append(_image_block(query_images[0]))
        user_content.append({"type": "text", "text": "\nReference image <img2>:"})
        user_content.append(_image_block(query_images[1]))
        user_content.append(
            {
                "type": "text",
                "text": (
                    f"\nGiven reference images <img1> and <img2> and the instruction: \"{inst_clean}\", "
                    f"{question} Candidate image:"
                ),
            }
        )
    else:
        user_content.append({"type": "text", "text": "Query image:"})
        user_content.append(_image_block(query_images[0]))
        user_content.append(
            {
                "type": "text",
                "text": (
                    f"\nGiven the query image and the instruction: \"{inst_clean}\", "
                    f"{question} Candidate image:"
                ),
            }
        )
    user_content.append(_image_block(candidate_image))
    user_content.append({"type": "text", "text": "\nAnswer with 'yes' or 'no' only."})

    return [
        {"role": "system", "content": [{"type": "text", "text": CIR_INSTRUCT_SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]


def build_vllm_prompt_and_images(
    processor: Any,
    query_images: list[Any],
    instruction: str,
    candidate_image: Any,
    model_mode: str = "reranker",
    instruct_override: str | None = None,
) -> tuple[str, list[Any]]:
    """Render the exact text prompt (with empty think tag for Qwen3) and ordered image list."""
    messages = build_reranker_messages(
        query_images=query_images,
        instruction=instruction,
        candidate_image=candidate_image,
        model_mode=model_mode,
        instruct_override=instruct_override,
    )
    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    # Qwen3-VL-Reranker / Qwen3 models expect empty thinking block before yes/no logit
    if model_mode == "reranker" and "<think>" not in prompt_text.split("<|im_start|>assistant")[-1]:
        prompt_text = prompt_text + "<think>\n\n</think>\n\n"

    ordered_images = list(query_images[:2]) + [candidate_image]
    return prompt_text, ordered_images
