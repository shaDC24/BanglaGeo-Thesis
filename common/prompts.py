# """
# Central prompt library -- ONE place to edit a prompt, instead of editing
# it inside 10 separate model scripts.

# Supports:
#     question_type : "entailment" | "mcq" | "word_problem" | "visual_problem"
#     prompt_type   : "zero_shot" | "cot" | "bangla"            (text-only types)
#                     "diagram" | "perception" | "diagram_perception"  (visual types)

# Usage:
#     from common.prompts import build_prompt
#     text = build_prompt("mcq", "cot", problem="...", options={"A": "...", "B": "...", "C": "...", "D": "..."})
#     text = build_prompt("entailment", "zero_shot", problem="...")
#     text = build_prompt("word_problem", "bangla", problem="...")
#     text = build_prompt("visual_problem", "diagram", problem="...")
#     text = build_prompt("visual_problem", "perception", problem="...", perception="...")
#     text = build_prompt("visual_problem", "diagram_perception", problem="...", perception="...")

# For visual_problem the caller also controls the image:
#     build_messages("visual_problem", "diagram", problem, image=pil_img)
#     build_messages("visual_problem", "perception", problem, perception="...")
#     build_messages("visual_problem", "diagram_perception", problem, perception="...", image=pil_img)

# PROMPT_TYPES_BY_QUESTION_TYPE maps each question type to the prompt_type
# strings that apply to it.  run_experiment.py uses this to validate --prompts.
# """

# from typing import Optional


# def _format_options(options: dict) -> str:
#     """options = {'A': '...', 'B': '...', 'C': '...', 'D': '...'}"""
#     return "\n".join(f"{key}){value}" for key, value in options.items())


# # ---------------------------------------------------------------------------
# # ZERO-SHOT (English instructions, "answer only, no reasoning")
# # ---------------------------------------------------------------------------
# def _zero_shot_entailment(problem: str, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding "
#         "Bengali mathematical terminology and expressing answers clearly in "
#         "English.Your task is to verify whether the following geometry statement "
#         "written in Bengali is True or False.\n"
#         f"Statement:{problem}\n"
#         "Requirements:\n\n"
#         "* Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "* Evaluate the statement using appropriate geometry concepts.\n"
#         "* Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
#         "* Provide only the correct option\n\n"
#         "Use exactly the following output format:\n"
#         "Answer: {True/False}"
#     )


# def _zero_shot_mcq(problem: str, options: dict, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding "
#         "Bengali mathematical terminology and expressing answers clearly in "
#         "English.Your task is to solve the following multiple-choice geometry "
#         "problem written in Bengali and select the correct option.\n\n"
#         f"Question: {problem}\n\n"
#         "Options:\n"
#         f"{_format_options(options)}\n\n"
#         "Requirements:\n"
#         "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "- Use the appropriate geometric concepts, theorems, and calculations internally.\n"
#         "- Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
#         "- Provide only the correct option\n\n"
#         "Use exactly the following output format:\n"
#         "Answer: {answer option}"
#     )


# def _zero_shot_word_problem(problem: str, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding "
#         "Bengali mathematical terminology and expressing answers clearly in "
#         "English.\n\n"
#         "Your task is to solve the following geometry problem written in Bengali "
#         "and provide the final answer in English.\n\n"
#         f"Question: {problem}\n\n"
#         "Requirements:\n"
#         "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "- Use the appropriate geometric concepts, theorems, and calculations internally.\n"
#         "- Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
#         "- Provide only the final answer.\n\n"
#         "Use exactly the following output format:\n"
#         "Answer: {answer}"
#     )


# # ---------------------------------------------------------------------------
# # ENGLISH CoT ("Let's think step by step", reasoning shown)
# # ---------------------------------------------------------------------------
# def _cot_entailment(problem: str, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
#         "terminology and expressing answers clearly in English.\n"
#         "Your task is to verify whether the following geometry statement written in Bengali is True\n"
#         "or False.\n\n"
#         f"Question: {problem}\n\n"
#         "Requirements:\n"
#         "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "- Reason step by step using appropriate geometry concepts to evaluate the statement's validity.\n"
#         "- Show your reasoning explicitly before giving the final answer.\n\n"
#         "Let's think step by step.\n\n"
#         "Use exactly the following output format:\n\n"
#         "Reasoning: {step-by-step reasoning}\n"
#         "Answer: {True/False}"
#     )


# def _cot_mcq(problem: str, options: dict, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
#         "terminology and expressing answers clearly in English.\n"
#         "Your task is to solve the following multiple-choice geometry problem written in Bengali and\n"
#         "select the correct option.\n\n"
#         f"Question: {problem}\n\n"
#         "Options:\n"
#         f"{_format_options(options)}\n\n"
#         "Requirements:\n"
#         "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "- Think through step by step using relevant geometric concepts and theorems "
#         "before deciding.\n"
#         "- Show your reasoning explicitly before giving the final answer.\n\n"
#         "Let's think step by step.\n\n"
#         "Use exactly the following output format:\n\n"
#         "Reasoning: {step-by-step reasoning}\n"
#         "Answer: {answer option}"
#     )


# def _cot_word_problem(problem: str, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
#         "terminology and expressing answers clearly in English.\n"
#         "Your task is to solve the following geometry problem written in Bengali and provide the\n"
#         "final answer in English.\n\n"
#         f"Question: {problem}\n\n"
#         "Requirements:\n"
#         "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "- Think through the problem step by step: identify given information, relevant geometric\n"
#         "concepts/theorems, and perform calculations sequentially.\n"
#         "- Show your reasoning explicitly before giving the final answer.\n\n"
#         "Let's think step by step.\n\n"
#         "Use exactly the following output format:\n\n"
#         "Reasoning: {step-by-step reasoning}\n"
#         "Answer: {answer}"
#     )


# # ---------------------------------------------------------------------------
# # BANGLA CoT (prompt itself in Bangla, reasoning shown)
# # ---------------------------------------------------------------------------
# def _bangla_entailment(problem: str, **_) -> str:
#     return (
#         "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
#         "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n"
#         "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির বক্তব্যটি সত্য নাকি মিথ্যা তা যাচাই করা।\n"
#         f"প্রশ্ন: {problem}\n"
#         "শর্ত:\n\n"
#         "* বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
#         "* প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করে ধাপে ধাপে চিন্তা করে বক্তব্যটি সঠিক কি না নির্ধারণ করো।\n"
#         "* শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n\n"
#         "উত্তর ঠিক এইভাবে লিখবে:\n"
#         "Reasoning: {step-by-step reasoning}\n\n"
#         "Answer: {answer option}"
#     )


# def _bangla_mcq(problem: str, options: dict, **_) -> str:
#     return (
#         "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
#         "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n\n"
#         "তোমার কাজ হলো নিচে দেওয়া বাংলা বহুনির্বাচনী জ্যামিতির প্রশ্নটি সমাধান করে সঠিক অপশনটি বেছে নেওয়া।\n\n"
#         f"প্রশ্ন: {problem}\n\n"
#         "অপশন:\n"
#         f"{_format_options(options)}\n\n"
#         "শর্ত:\n\n"
#         "- বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
#         "- প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
#         "- শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত অপশনটি দেবে।\n\n"
#         "উত্তর ঠিক এইভাবে লিখবে:\n\n"
#         "Reasoning: {step-by-step reasoning}\n\n"
#         "Answer: {answer option}"
#     )


# def _bangla_word_problem(problem: str, **_) -> str:
#     return (
#         "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
#         "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n\n"
#         "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির সমস্যাটি সমাধান করা এবং শেষ উত্তরটি ইংরেজিতে দেওয়া।\n\n"
#         f"প্রশ্ন: {problem}\n\n"
#         "শর্ত:\n\n"
#         "- বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
#         "- প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
#         "- শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n"
#         "উত্তর ঠিক এইভাবে লিখবে:\n\n"
#         "Reasoning: {step-by-step reasoning}\n\n"
#         "Answer: {answer}"
#     )


# # ---------------------------------------------------------------------------
# # VISUAL PROBLEM — three distinct prompt strategies
# #
# #   diagram            : image passed to the model; text prompt references diagram
# #   perception         : no image; text prompt includes the Perceptions description
# #   diagram_perception : image + Perceptions description both provided
# #
# # All three are CoT (show reasoning) because visual problems always benefit
# # from explicit step-by-step reasoning.
# # ---------------------------------------------------------------------------

# _VP_HEADER = (
#     "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
#     "terminology and expressing answers clearly in English.\n"
# )

# _VP_REQUIREMENTS = (
#     "Requirements:\n\n"
#     "- Analyze the image carefully to understand all geometric relationships and constraints\n"
#     "  (points, angles, lengths, labels).\n"
#     "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#     "- Reason step by step, combining visual and textual information to reach the answer.\n"
#     "- Show your reasoning explicitly before giving the final answer.\n\n"
#     "Let's think step by step.\n\n"
#     "Use exactly the following output format:\n\n"
#     "Reasoning: {step-by-step reasoning}\n"
#     "Answer: {answer}"
# )

# _VP_REQUIREMENTS_PERCEPTION = (
#     "Requirements:\n\n"
#     "- Analyze the description carefully to understand all geometric relationships and constraints\n"
#     "  (points, angles, lengths, labels).\n"
#     "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#     "- Reason step by step, combining the description and textual information to reach the answer.\n"
#     "- Show your reasoning explicitly before giving the final answer.\n\n"
#     "Let's think step by step.\n\n"
#     "Use exactly the following output format:\n\n"
#     "Reasoning: {step-by-step reasoning}\n"
#     "Answer: {answer}"
# )


# def _diagram_visual_problem(problem: str, **_) -> str:
#     """Prompt for Diagram + Question mode (image is injected separately by build_messages)."""
#     return (
#         _VP_HEADER
#         + "Your task is to solve the following geometry problem written in Bengali."
#         " Use the diagram given with the problem statement.\n\n"
#         f"Question: {problem}\n"
#         "Here is a diagram that shows a geometric figure.\n"
#         "Diagram: [see attached image]\n\n"
#         + _VP_REQUIREMENTS
#     )


# def _perception_visual_problem(problem: str, perception: str = "", **_) -> str:
#     """Prompt for Perception + Question mode (text description only, no image)."""
#     perception = perception or ""
#     return (
#         _VP_HEADER
#         + "Your task is to solve the following geometry problem written in Bengali."
#         " Use the description of the diagram given with the problem statement.\n\n"
#         f"Question: {problem}\n\n"
#         f"Description: {perception}\n\n"
#         + _VP_REQUIREMENTS_PERCEPTION
#     )


# def _diagram_perception_visual_problem(problem: str, perception: str = "", **_) -> str:
#     """Prompt for Diagram + Perception + Question mode (image + text description)."""
#     perception = perception or ""
#     return (
#         _VP_HEADER
#         + "Your task is to solve the following geometry problem written in Bengali."
#         " Use the diagram and the description of the diagram given with the problem statement.\n\n"
#         f"Question: {problem}\n"
#         f"Description: {perception}\n\n"
#         "Here is a diagram that shows a geometric figure.\n"
#         "Diagram: [see attached image]\n\n"
#         + _VP_REQUIREMENTS
#     )


# # ---------------------------------------------------------------------------
# # Registry: (question_type, prompt_type) -> builder function
# # ---------------------------------------------------------------------------
# _BUILDERS = {
#     # --- text-only question types ------------------------------------------
#     ("entailment",    "zero_shot"): _zero_shot_entailment,
#     ("entailment",    "cot"):       _cot_entailment,
#     ("entailment",    "bangla"):    _bangla_entailment,
#     ("mcq",           "zero_shot"): _zero_shot_mcq,
#     ("mcq",           "cot"):       _cot_mcq,
#     ("mcq",           "bangla"):    _bangla_mcq,
#     ("word_problem",  "zero_shot"): _zero_shot_word_problem,
#     ("word_problem",  "cot"):       _cot_word_problem,
#     ("word_problem",  "bangla"):    _bangla_word_problem,
#     # --- visual_problem: 3 distinct strategies (all CoT) -------------------
#     ("visual_problem", "diagram"):            _diagram_visual_problem,
#     ("visual_problem", "perception"):         _perception_visual_problem,
#     ("visual_problem", "diagram_perception"): _diagram_perception_visual_problem,
# }

# QUESTION_TYPES = ("entailment", "mcq", "word_problem", "visual_problem")

# # Prompt types valid for each question type.
# # run_experiment.py uses this to restrict --prompts to the correct set.
# PROMPT_TYPES_BY_QUESTION_TYPE = {
#     "entailment":    ("zero_shot", "cot", "bangla"),
#     "mcq":           ("zero_shot", "cot", "bangla"),
#     "word_problem":  ("zero_shot", "cot", "bangla"),
#     "visual_problem": ("diagram", "perception", "diagram_perception"),
# }

# # Flat union used wherever a single list is needed (e.g. argparse choices).
# PROMPT_TYPES = tuple(dict.fromkeys(
#     pt for pts in PROMPT_TYPES_BY_QUESTION_TYPE.values() for pt in pts
# ))


# def build_prompt(
#     question_type: str,
#     prompt_type: str,
#     problem: str,
#     options: Optional[dict] = None,
#     perception: str = "",
# ) -> str:
#     key = (question_type, prompt_type)
#     if key not in _BUILDERS:
#         valid = PROMPT_TYPES_BY_QUESTION_TYPE.get(question_type, ())
#         raise ValueError(
#             f"No prompt builder for question_type={question_type!r}, "
#             f"prompt_type={prompt_type!r}. "
#             f"Valid prompt types for {question_type!r}: {valid}."
#         )
#     return _BUILDERS[key](problem=problem, options=options or {}, perception=perception)


# def build_messages(
#     question_type: str,
#     prompt_type: str,
#     problem: str,
#     options: Optional[dict] = None,
#     image=None,
#     perception: str = "",
# ) -> list:
#     """Returns the chat-template ``messages`` list.

#     Parameters
#     ----------
#     image : PIL.Image or None
#         Required for visual_problem prompt_types ``diagram`` and
#         ``diagram_perception``; ignored for all other types.
#     perception : str
#         The ``Perceptions`` column value from the dataset row.  Required for
#         visual_problem prompt_types ``perception`` and
#         ``diagram_perception``; ignored for all other types.
#     """
#     text = build_prompt(question_type, prompt_type, problem, options,
#                         perception=perception)
#     content = [{"type": "text", "text": text}]
#     # Images go before the text in the content list (standard multimodal convention).
#     if image is not None:
#         content.insert(0, {"type": "image", "image": image})
#     return [{"role": "user", "content": content}]




"""
Central prompt library -- ONE place to edit a prompt, instead of editing
it inside 10 separate model scripts.
 
Supports:
    question_type : "entailment" | "mcq" | "word_problem" | "visual_problem"
    prompt_type   : "zero_shot" | "cot" | "bangla"            (text-only types)
                    "diagram" | "perception" | "diagram_perception"  (visual types)
 
Usage:
    from common.prompts import build_prompt
    text = build_prompt("mcq", "cot", problem="...", options={"A": "...", "B": "...", "C": "...", "D": "..."})
    text = build_prompt("entailment", "zero_shot", problem="...")
    text = build_prompt("word_problem", "bangla", problem="...")
    text = build_prompt("visual_problem", "diagram", problem="...")
    text = build_prompt("visual_problem", "perception", problem="...", perception="...")
    text = build_prompt("visual_problem", "diagram_perception", problem="...", perception="...")
 
For visual_problem the caller also controls the image:
    build_messages("visual_problem", "diagram", problem, image=pil_img)
    build_messages("visual_problem", "perception", problem, perception="...")
    build_messages("visual_problem", "diagram_perception", problem, perception="...", image=pil_img)
 
PROMPT_TYPES_BY_QUESTION_TYPE maps each question type to the prompt_type
strings that apply to it.  run_experiment.py uses this to validate --prompts.
"""
 
from typing import Optional
 
 
def _format_options(options: dict) -> str:
    """options = {'A': '...', 'B': '...', 'C': '...', 'D': '...'}"""
    return "\n".join(f"{key}){value}" for key, value in options.items())
 
 
# ---------------------------------------------------------------------------
# ZERO-SHOT (English instructions, "answer only, no reasoning")
# ---------------------------------------------------------------------------
def _zero_shot_entailment(problem: str, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding "
        "Bengali mathematical terminology and expressing answers clearly in "
        "English.Your task is to verify whether the following geometry statement "
        "written in Bengali is True or False.\n"
        f"Statement:{problem}\n"
        "Requirements:\n\n"
        "* Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "* Evaluate the statement using appropriate geometry concepts.\n"
        "* Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
        "* Provide only the correct option\n\n"
        "Use exactly the following output format:\n"
        "Answer: {True/False}"
    )
 
 
def _zero_shot_mcq(problem: str, options: dict, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding "
        "Bengali mathematical terminology and expressing answers clearly in "
        "English.Your task is to solve the following multiple-choice geometry "
        "problem written in Bengali and select the correct option.\n\n"
        f"Question: {problem}\n\n"
        "Options:\n"
        f"{_format_options(options)}\n\n"
        "Requirements:\n"
        "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "- Use the appropriate geometric concepts, theorems, and calculations internally.\n"
        "- Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
        "- Provide only the correct option\n\n"
        "Use exactly the following output format:\n"
        "Answer: {answer option}"
    )
 
 
def _zero_shot_word_problem(problem: str, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding "
        "Bengali mathematical terminology and expressing answers clearly in "
        "English.\n\n"
        "Your task is to solve the following geometry problem written in Bengali "
        "and provide the final answer in English.\n\n"
        f"Question: {problem}\n\n"
        "Requirements:\n"
        "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "- Use the appropriate geometric concepts, theorems, and calculations internally.\n"
        "- Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
        "- Provide only the final answer.\n\n"
        "Use exactly the following output format:\n"
        "Answer: {answer}"
    )
 
 
# ---------------------------------------------------------------------------
# ENGLISH CoT ("Let's think step by step", reasoning shown)
# ---------------------------------------------------------------------------
def _cot_entailment(problem: str, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
        "terminology and expressing answers clearly in English.\n"
        "Your task is to verify whether the following geometry statement written in Bengali is True\n"
        "or False.\n\n"
        f"Question: {problem}\n\n"
        "Requirements:\n"
        "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "- Reason step by step using appropriate geometry concepts to evaluate the statement's validity.\n"
        "- Show your reasoning explicitly before giving the final answer.\n\n"
        "Let's think step by step.\n\n"
        "Use exactly the following output format:\n\n"
        "Reasoning: {step-by-step reasoning}\n"
        "Answer: {True/False}"
    )
 
 
def _cot_mcq(problem: str, options: dict, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
        "terminology and expressing answers clearly in English.\n"
        "Your task is to solve the following multiple-choice geometry problem written in Bengali and\n"
        "select the correct option.\n\n"
        f"Question: {problem}\n\n"
        "Options:\n"
        f"{_format_options(options)}\n\n"
        "Requirements:\n"
        "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "- Think through step by step using relevant geometric concepts and theorems "
        "before deciding.\n"
        "- Show your reasoning explicitly before giving the final answer.\n\n"
        "Let's think step by step.\n\n"
        "Use exactly the following output format:\n\n"
        "Reasoning: {step-by-step reasoning}\n"
        "Answer: {answer option}"
    )
 
 
def _cot_word_problem(problem: str, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
        "terminology and expressing answers clearly in English.\n"
        "Your task is to solve the following geometry problem written in Bengali and provide the\n"
        "final answer in English.\n\n"
        f"Question: {problem}\n\n"
        "Requirements:\n"
        "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "- Think through the problem step by step: identify given information, relevant geometric\n"
        "concepts/theorems, and perform calculations sequentially.\n"
        "- Show your reasoning explicitly before giving the final answer.\n\n"
        "Let's think step by step.\n\n"
        "Use exactly the following output format:\n\n"
        "Reasoning: {step-by-step reasoning}\n"
        "Answer: {answer}"
    )
 
 
# ---------------------------------------------------------------------------
# BANGLA CoT (prompt itself in Bangla, reasoning shown)
# ---------------------------------------------------------------------------
def _bangla_entailment(problem: str, **_) -> str:
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির বক্তব্যটি সত্য নাকি মিথ্যা তা যাচাই করা।\n"
        f"প্রশ্ন: {problem}\n"
        "শর্ত:\n\n"
        "* বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "* প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করে ধাপে ধাপে চিন্তা করে বক্তব্যটি সঠিক কি না নির্ধারণ করো।\n"
        "* শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n\n"
        "উত্তর ঠিক এইভাবে লিখবে:\n"
        "Reasoning: {step-by-step reasoning}\n\n"
        "Answer: {answer option}"
    )
 
 
def _bangla_mcq(problem: str, options: dict, **_) -> str:
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা বহুনির্বাচনী জ্যামিতির প্রশ্নটি সমাধান করে সঠিক অপশনটি বেছে নেওয়া।\n\n"
        f"প্রশ্ন: {problem}\n\n"
        "অপশন:\n"
        f"{_format_options(options)}\n\n"
        "শর্ত:\n\n"
        "- বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "- প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
        "- শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত অপশনটি দেবে।\n\n"
        "উত্তর ঠিক এইভাবে লিখবে:\n\n"
        "Reasoning: {step-by-step reasoning}\n\n"
        "Answer: {answer option}"
    )
 
 
def _bangla_word_problem(problem: str, **_) -> str:
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির সমস্যাটি সমাধান করা এবং শেষ উত্তরটি ইংরেজিতে দেওয়া।\n\n"
        f"প্রশ্ন: {problem}\n\n"
        "শর্ত:\n\n"
        "- বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "- প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
        "- শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n"
        "উত্তর ঠিক এইভাবে লিখবে:\n\n"
        "Reasoning: {step-by-step reasoning}\n\n"
        "Answer: {answer}"
    )
 
 
# ---------------------------------------------------------------------------
# VISUAL PROBLEM — three distinct prompt strategies
#
#   diagram            : image passed to the model; text prompt references diagram
#   perception         : no image; text prompt includes the Perceptions description
#   diagram_perception : image + Perceptions description both provided
#
# All three are CoT (show reasoning) because visual problems always benefit
# from explicit step-by-step reasoning.
# ---------------------------------------------------------------------------
 
_VP_HEADER = (
    "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
    "terminology and expressing answers clearly in English.\n"
)
 
_VP_REQUIREMENTS = (
    "Requirements:\n\n"
    "- Analyze the image carefully to understand all geometric relationships and constraints\n"
    "  (points, angles, lengths, labels).\n"
    "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
    "- Reason step by step, combining visual and textual information to reach the answer.\n"
    "- Show your reasoning explicitly before giving the final answer.\n\n"
    "Let's think step by step.\n\n"
    "Use exactly the following output format:\n\n"
    "Reasoning: {step-by-step reasoning}\n"
    "Answer: {answer}"
)
 
_VP_REQUIREMENTS_PERCEPTION = (
    "Requirements:\n\n"
    "- Analyze the description carefully to understand all geometric relationships and constraints\n"
    "  (points, angles, lengths, labels).\n"
    "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
    "- Reason step by step, combining the description and textual information to reach the answer.\n"
    "- Show your reasoning explicitly before giving the final answer.\n\n"
    "Let's think step by step.\n\n"
    "Use exactly the following output format:\n\n"
    "Reasoning: {step-by-step reasoning}\n"
    "Answer: {answer}"
)
 
 
def _diagram_visual_problem(problem: str, **_) -> str:
    """Prompt for Diagram + Question mode (image is injected separately by build_messages)."""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n"
        "Here is a diagram that shows a geometric figure.\n"
        "Diagram: [see attached image]\n\n"
        + _VP_REQUIREMENTS
    )
 
 
def _perception_visual_problem(problem: str, perception: str = "", **_) -> str:
    """Prompt for Perception + Question mode (text description only, no image)."""
    perception = perception or ""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the description of the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n\n"
        f"Description: {perception}\n\n"
        + _VP_REQUIREMENTS_PERCEPTION
    )
 
 
def _diagram_perception_visual_problem(problem: str, perception: str = "", **_) -> str:
    """Prompt for Diagram + Perception + Question mode (image + text description). [CoT]"""
    perception = perception or ""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the diagram and the description of the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n"
        f"Description: {perception}\n\n"
        "Here is a diagram that shows a geometric figure.\n"
        "Diagram: [see attached image]\n\n"
        + _VP_REQUIREMENTS
    )
 
 
# ---------------------------------------------------------------------------
# VISUAL PROBLEM — ZERO-SHOT variants (answer only, no reasoning shown)
#
#   diagram_zs            : image passed to model; answer only
#   perception_zs         : text description only; answer only
#   diagram_perception_zs : image + description; answer only
# ---------------------------------------------------------------------------
 
_VP_REQUIREMENTS_ZS = (
    "Requirements:\n\n"
    "* Analyze the image carefully to understand all geometric relationships and constraints"
    "  (points, angles, lengths, labels).\n"
    "* Interpret the Bengali mathematical language and geometry terminology accurately.\n"
    "* Use the appropriate geometric concepts, theorems, and calculations internally.\n"
    "* Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
    "* Provide only the final answer.\n\n"
    "Use exactly the following output format:\n\n"
    "Answer: {answer}"
)
 
_VP_REQUIREMENTS_PERCEPTION_ZS = (
    "Requirements:\n\n"
    "* Analyze the given description carefully to understand all geometric relationships and constraints"
    "  (points, angles, lengths, labels).\n"
    "* Interpret the Bengali mathematical language and geometry terminology accurately.\n"
    "* Use the appropriate geometric concepts, theorems, and calculations internally.\n"
    "* Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
    "* Provide only the final answer.\n\n"
    "Use exactly the following output format:\n\n"
    "Answer: {answer}"
)
 
 
def _diagram_zs_visual_problem(problem: str, **_) -> str:
    """Zero-shot prompt for Diagram + Question mode (image injected separately)."""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n"
        "Here is a diagram that shows a geometric figure.\n"
        "Diagram: [see attached image]\n\n"
        + _VP_REQUIREMENTS_ZS
    )
 
 
def _perception_zs_visual_problem(problem: str, perception: str = "", **_) -> str:
    """Zero-shot prompt for Perception + Question mode (text description only, no image)."""
    perception = perception or ""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the description of the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n\n"
        f"Description: {perception}\n\n"
        + _VP_REQUIREMENTS_PERCEPTION_ZS
    )
 
 
def _diagram_perception_zs_visual_problem(problem: str, perception: str = "", **_) -> str:
    """Zero-shot prompt for Diagram + Perception + Question mode (image + text description)."""
    perception = perception or ""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the diagram and the description of the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n"
        f"Description: {perception}\n\n"
        "Here is a diagram that shows a geometric figure.\n"
        "Diagram: [see attached image]\n\n"
        + _VP_REQUIREMENTS_ZS
    )
 
 
# ---------------------------------------------------------------------------
# VISUAL PROBLEM — BANGLA CoT variants
# (prompt instruction text written in Bengali; reasoning shown)
#
#   diagram_bangla            : image + Bengali instructions; CoT
#   perception_bangla         : text description + Bengali instructions; CoT
#   diagram_perception_bangla : image + description + Bengali instructions; CoT
# ---------------------------------------------------------------------------
 
_VP_BANGLA_FOOTER = (
    "উত্তর ঠিক এইভাবে লিখবে:\n\n"
    "Reasoning: {step-by-step reasoning}\n\n"
    "Answer: {answer}"
)
 
 
def _diagram_bangla_visual_problem(problem: str, **_) -> str:
    """Bangla CoT prompt for Diagram + Question mode (image injected separately)."""
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির সমস্যাটি সমাধান করা এবং শেষ উত্তরটি ইংরেজিতে দেওয়া।"
        "প্রশ্নের সঙ্গে ছবি বা চিত্র দেওয়া, ছবিটি ভালোভাবে দেখে সেখানে থাকা জ্যামিতিক সম্পর্ক ও তথ্য "
        "বুঝে সমস্যাটি সমাধান করবে।\n"
        f"প্রশ্ন: {problem}\n"
        "চিত্র: [সংযুক্ত ছবি দেখুন]\n\n"
        "শর্ত:\n"
        "বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
        "ছবিতে দেওয়া সব গুরুত্বপূর্ণ তথ্য ভালোভাবে বিশ্লেষণ করবে।\n"
        "শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n"
        + _VP_BANGLA_FOOTER
    )
 
 
def _perception_bangla_visual_problem(problem: str, perception: str = "", **_) -> str:
    """Bangla CoT prompt for Perception + Question mode (text description only)."""
    perception = perception or ""
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির সমস্যাটি সমাধান করা এবং শেষ উত্তরটি ইংরেজিতে দেওয়া।"
        "প্রশ্নের সঙ্গে চিত্রের বর্ণনা দেওয়া , চিত্রের বর্ণনা ভালোভাবে দেখে সেখানে থাকা জ্যামিতিক সম্পর্ক "
        "ও তথ্য বুঝে সমস্যাটি সমাধান করবে।\n"
        f"প্রশ্ন: {problem}\n"
        f"বর্ণনা: {perception}\n\n"
        "শর্ত:\n"
        "বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
        "চিত্রের বর্ণনাতে দেওয়া সব গুরুত্বপূর্ণ তথ্য ভালোভাবে বিশ্লেষণ করবে।\n"
        "শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n"
        + _VP_BANGLA_FOOTER
    )
 
 
def _diagram_perception_bangla_visual_problem(problem: str, perception: str = "", **_) -> str:
    """Bangla CoT prompt for Diagram + Perception + Question mode (image + text description)."""
    perception = perception or ""
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির সমস্যাটি সমাধান করা এবং শেষ উত্তরটি ইংরেজিতে দেওয়া।"
        "প্রশ্নের সঙ্গে ছবি বা চিত্র ও চিত্রের বর্ণনা দেওয়া ,চিত্র ও চিত্রের বর্ণনা ভালোভাবে দেখে সেখানে "
        "থাকা জ্যামিতিক সম্পর্ক ও তথ্য বুঝে সমস্যাটি সমাধান করবে।\n"
        f"প্রশ্ন: {problem}\n"
        f"বর্ণনা: {perception}\n"
        "চিত্র: [সংযুক্ত ছবি দেখুন]\n\n"
        "শর্ত:\n"
        "বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
        "ছবি ও ছবির বর্ণনাতে দেওয়া সব গুরুত্বপূর্ণ তথ্য ভালোভাবে বিশ্লেষণ করবে।\n"
        "শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n"
        + _VP_BANGLA_FOOTER
    )
 
 
# ---------------------------------------------------------------------------
# Registry: (question_type, prompt_type) -> builder function
# ---------------------------------------------------------------------------
_BUILDERS = {
    # --- text-only question types ------------------------------------------
    ("entailment",    "zero_shot"): _zero_shot_entailment,
    ("entailment",    "cot"):       _cot_entailment,
    ("entailment",    "bangla"):    _bangla_entailment,
    ("mcq",           "zero_shot"): _zero_shot_mcq,
    ("mcq",           "cot"):       _cot_mcq,
    ("mcq",           "bangla"):    _bangla_mcq,
    ("word_problem",  "zero_shot"): _zero_shot_word_problem,
    ("word_problem",  "cot"):       _cot_word_problem,
    ("word_problem",  "bangla"):    _bangla_word_problem,
    # --- visual_problem: 3 English-CoT strategies --------------------------
    ("visual_problem", "diagram"):            _diagram_visual_problem,
    ("visual_problem", "perception"):         _perception_visual_problem,
    ("visual_problem", "diagram_perception"): _diagram_perception_visual_problem,
    # --- visual_problem: 3 zero-shot strategies ----------------------------
    ("visual_problem", "diagram_zs"):            _diagram_zs_visual_problem,
    ("visual_problem", "perception_zs"):         _perception_zs_visual_problem,
    ("visual_problem", "diagram_perception_zs"): _diagram_perception_zs_visual_problem,
    # # --- visual_problem: 3 Bangla CoT strategies ---------------------------
    ("visual_problem", "diagram_bangla"):            _diagram_bangla_visual_problem,
    ("visual_problem", "perception_bangla"):         _perception_bangla_visual_problem,
    ("visual_problem", "diagram_perception_bangla"): _diagram_perception_bangla_visual_problem,
}
 
QUESTION_TYPES = ("entailment", "mcq", "word_problem", "visual_problem")
 
# Prompt types valid for each question type.
# run_experiment.py uses this to restrict --prompts to the correct set.
PROMPT_TYPES_BY_QUESTION_TYPE = {
    "entailment":    ("zero_shot", "cot", "bangla"),
    "mcq":           ("zero_shot", "cot", "bangla"),
    "word_problem":  ("zero_shot", "cot", "bangla"),
    "visual_problem": (
        # CoT (English) -- disabled per current experiment plan; see the
        # matching commented-out entries in _BUILDERS above.
        "diagram", "perception", "diagram_perception",
        # Zero-shot (English)
        "diagram_zs", "perception_zs", "diagram_perception_zs",
        # Bangla CoT
        "diagram_bangla", "perception_bangla", "diagram_perception_bangla",
    ),
}
 
# Flat union used wherever a single list is needed (e.g. argparse choices).
PROMPT_TYPES = tuple(dict.fromkeys(
    pt for pts in PROMPT_TYPES_BY_QUESTION_TYPE.values() for pt in pts
))
 
 
def build_prompt(
    question_type: str,
    prompt_type: str,
    problem: str,
    options: Optional[dict] = None,
    perception: str = "",
) -> str:
    key = (question_type, prompt_type)
    if key not in _BUILDERS:
        valid = PROMPT_TYPES_BY_QUESTION_TYPE.get(question_type, ())
        raise ValueError(
            f"No prompt builder for question_type={question_type!r}, "
            f"prompt_type={prompt_type!r}. "
            f"Valid prompt types for {question_type!r}: {valid}."
        )
    return _BUILDERS[key](problem=problem, options=options or {}, perception=perception)
 
 
def build_messages(
    question_type: str,
    prompt_type: str,
    problem: str,
    options: Optional[dict] = None,
    image=None,
    perception: str = "",
) -> list:
    """Returns the chat-template ``messages`` list.
 
    Parameters
    ----------
    image : PIL.Image or None
        Pass a PIL image for visual_problem prompt_types that include a
        diagram: ``diagram``, ``diagram_perception``,
        ``diagram_zs``, ``diagram_perception_zs``,
        ``diagram_bangla``, ``diagram_perception_bangla``.
        Ignored for all other types.
    perception : str
        The ``Perceptions`` column value from the dataset row.
        Required for visual_problem prompt_types that include a description:
        ``perception``, ``diagram_perception``,
        ``perception_zs``, ``diagram_perception_zs``,
        ``perception_bangla``, ``diagram_perception_bangla``.
        Ignored for all other types.
    """
    text = build_prompt(question_type, prompt_type, problem, options,
                        perception=perception)
    content = [{"type": "text", "text": text}]
    # Images go before the text in the content list (standard multimodal convention).
    if image is not None:
        content.insert(0, {"type": "image", "image": image})
    return [{"role": "user", "content": content}]# """
# Central prompt library -- ONE place to edit a prompt, instead of editing
# it inside 10 separate model scripts.

# Supports:
#     question_type : "entailment" | "mcq" | "word_problem" | "visual_problem"
#     prompt_type   : "zero_shot" | "cot" | "bangla"            (text-only types)
#                     "diagram" | "perception" | "diagram_perception"  (visual types)

# Usage:
#     from common.prompts import build_prompt
#     text = build_prompt("mcq", "cot", problem="...", options={"A": "...", "B": "...", "C": "...", "D": "..."})
#     text = build_prompt("entailment", "zero_shot", problem="...")
#     text = build_prompt("word_problem", "bangla", problem="...")
#     text = build_prompt("visual_problem", "diagram", problem="...")
#     text = build_prompt("visual_problem", "perception", problem="...", perception="...")
#     text = build_prompt("visual_problem", "diagram_perception", problem="...", perception="...")

# For visual_problem the caller also controls the image:
#     build_messages("visual_problem", "diagram", problem, image=pil_img)
#     build_messages("visual_problem", "perception", problem, perception="...")
#     build_messages("visual_problem", "diagram_perception", problem, perception="...", image=pil_img)

# PROMPT_TYPES_BY_QUESTION_TYPE maps each question type to the prompt_type
# strings that apply to it.  run_experiment.py uses this to validate --prompts.
# """

# from typing import Optional


# def _format_options(options: dict) -> str:
#     """options = {'A': '...', 'B': '...', 'C': '...', 'D': '...'}"""
#     return "\n".join(f"{key}){value}" for key, value in options.items())


# # ---------------------------------------------------------------------------
# # ZERO-SHOT (English instructions, "answer only, no reasoning")
# # ---------------------------------------------------------------------------
# def _zero_shot_entailment(problem: str, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding "
#         "Bengali mathematical terminology and expressing answers clearly in "
#         "English.Your task is to verify whether the following geometry statement "
#         "written in Bengali is True or False.\n"
#         f"Statement:{problem}\n"
#         "Requirements:\n\n"
#         "* Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "* Evaluate the statement using appropriate geometry concepts.\n"
#         "* Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
#         "* Provide only the correct option\n\n"
#         "Use exactly the following output format:\n"
#         "Answer: {True/False}"
#     )


# def _zero_shot_mcq(problem: str, options: dict, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding "
#         "Bengali mathematical terminology and expressing answers clearly in "
#         "English.Your task is to solve the following multiple-choice geometry "
#         "problem written in Bengali and select the correct option.\n\n"
#         f"Question: {problem}\n\n"
#         "Options:\n"
#         f"{_format_options(options)}\n\n"
#         "Requirements:\n"
#         "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "- Use the appropriate geometric concepts, theorems, and calculations internally.\n"
#         "- Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
#         "- Provide only the correct option\n\n"
#         "Use exactly the following output format:\n"
#         "Answer: {answer option}"
#     )


# def _zero_shot_word_problem(problem: str, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding "
#         "Bengali mathematical terminology and expressing answers clearly in "
#         "English.\n\n"
#         "Your task is to solve the following geometry problem written in Bengali "
#         "and provide the final answer in English.\n\n"
#         f"Question: {problem}\n\n"
#         "Requirements:\n"
#         "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "- Use the appropriate geometric concepts, theorems, and calculations internally.\n"
#         "- Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
#         "- Provide only the final answer.\n\n"
#         "Use exactly the following output format:\n"
#         "Answer: {answer}"
#     )


# # ---------------------------------------------------------------------------
# # ENGLISH CoT ("Let's think step by step", reasoning shown)
# # ---------------------------------------------------------------------------
# def _cot_entailment(problem: str, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
#         "terminology and expressing answers clearly in English.\n"
#         "Your task is to verify whether the following geometry statement written in Bengali is True\n"
#         "or False.\n\n"
#         f"Question: {problem}\n\n"
#         "Requirements:\n"
#         "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "- Reason step by step using appropriate geometry concepts to evaluate the statement's validity.\n"
#         "- Show your reasoning explicitly before giving the final answer.\n\n"
#         "Let's think step by step.\n\n"
#         "Use exactly the following output format:\n\n"
#         "Reasoning: {step-by-step reasoning}\n"
#         "Answer: {True/False}"
#     )


# def _cot_mcq(problem: str, options: dict, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
#         "terminology and expressing answers clearly in English.\n"
#         "Your task is to solve the following multiple-choice geometry problem written in Bengali and\n"
#         "select the correct option.\n\n"
#         f"Question: {problem}\n\n"
#         "Options:\n"
#         f"{_format_options(options)}\n\n"
#         "Requirements:\n"
#         "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "- Think through step by step using relevant geometric concepts and theorems "
#         "before deciding.\n"
#         "- Show your reasoning explicitly before giving the final answer.\n\n"
#         "Let's think step by step.\n\n"
#         "Use exactly the following output format:\n\n"
#         "Reasoning: {step-by-step reasoning}\n"
#         "Answer: {answer option}"
#     )


# def _cot_word_problem(problem: str, **_) -> str:
#     return (
#         "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
#         "terminology and expressing answers clearly in English.\n"
#         "Your task is to solve the following geometry problem written in Bengali and provide the\n"
#         "final answer in English.\n\n"
#         f"Question: {problem}\n\n"
#         "Requirements:\n"
#         "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#         "- Think through the problem step by step: identify given information, relevant geometric\n"
#         "concepts/theorems, and perform calculations sequentially.\n"
#         "- Show your reasoning explicitly before giving the final answer.\n\n"
#         "Let's think step by step.\n\n"
#         "Use exactly the following output format:\n\n"
#         "Reasoning: {step-by-step reasoning}\n"
#         "Answer: {answer}"
#     )


# # ---------------------------------------------------------------------------
# # BANGLA CoT (prompt itself in Bangla, reasoning shown)
# # ---------------------------------------------------------------------------
# def _bangla_entailment(problem: str, **_) -> str:
#     return (
#         "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
#         "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n"
#         "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির বক্তব্যটি সত্য নাকি মিথ্যা তা যাচাই করা।\n"
#         f"প্রশ্ন: {problem}\n"
#         "শর্ত:\n\n"
#         "* বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
#         "* প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করে ধাপে ধাপে চিন্তা করে বক্তব্যটি সঠিক কি না নির্ধারণ করো।\n"
#         "* শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n\n"
#         "উত্তর ঠিক এইভাবে লিখবে:\n"
#         "Reasoning: {step-by-step reasoning}\n\n"
#         "Answer: {answer option}"
#     )


# def _bangla_mcq(problem: str, options: dict, **_) -> str:
#     return (
#         "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
#         "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n\n"
#         "তোমার কাজ হলো নিচে দেওয়া বাংলা বহুনির্বাচনী জ্যামিতির প্রশ্নটি সমাধান করে সঠিক অপশনটি বেছে নেওয়া।\n\n"
#         f"প্রশ্ন: {problem}\n\n"
#         "অপশন:\n"
#         f"{_format_options(options)}\n\n"
#         "শর্ত:\n\n"
#         "- বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
#         "- প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
#         "- শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত অপশনটি দেবে।\n\n"
#         "উত্তর ঠিক এইভাবে লিখবে:\n\n"
#         "Reasoning: {step-by-step reasoning}\n\n"
#         "Answer: {answer option}"
#     )


# def _bangla_word_problem(problem: str, **_) -> str:
#     return (
#         "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
#         "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n\n"
#         "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির সমস্যাটি সমাধান করা এবং শেষ উত্তরটি ইংরেজিতে দেওয়া।\n\n"
#         f"প্রশ্ন: {problem}\n\n"
#         "শর্ত:\n\n"
#         "- বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
#         "- প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
#         "- শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n"
#         "উত্তর ঠিক এইভাবে লিখবে:\n\n"
#         "Reasoning: {step-by-step reasoning}\n\n"
#         "Answer: {answer}"
#     )


# # ---------------------------------------------------------------------------
# # VISUAL PROBLEM — three distinct prompt strategies
# #
# #   diagram            : image passed to the model; text prompt references diagram
# #   perception         : no image; text prompt includes the Perceptions description
# #   diagram_perception : image + Perceptions description both provided
# #
# # All three are CoT (show reasoning) because visual problems always benefit
# # from explicit step-by-step reasoning.
# # ---------------------------------------------------------------------------

# _VP_HEADER = (
#     "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
#     "terminology and expressing answers clearly in English.\n"
# )

# _VP_REQUIREMENTS = (
#     "Requirements:\n\n"
#     "- Analyze the image carefully to understand all geometric relationships and constraints\n"
#     "  (points, angles, lengths, labels).\n"
#     "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#     "- Reason step by step, combining visual and textual information to reach the answer.\n"
#     "- Show your reasoning explicitly before giving the final answer.\n\n"
#     "Let's think step by step.\n\n"
#     "Use exactly the following output format:\n\n"
#     "Reasoning: {step-by-step reasoning}\n"
#     "Answer: {answer}"
# )

# _VP_REQUIREMENTS_PERCEPTION = (
#     "Requirements:\n\n"
#     "- Analyze the description carefully to understand all geometric relationships and constraints\n"
#     "  (points, angles, lengths, labels).\n"
#     "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
#     "- Reason step by step, combining the description and textual information to reach the answer.\n"
#     "- Show your reasoning explicitly before giving the final answer.\n\n"
#     "Let's think step by step.\n\n"
#     "Use exactly the following output format:\n\n"
#     "Reasoning: {step-by-step reasoning}\n"
#     "Answer: {answer}"
# )


# def _diagram_visual_problem(problem: str, **_) -> str:
#     """Prompt for Diagram + Question mode (image is injected separately by build_messages)."""
#     return (
#         _VP_HEADER
#         + "Your task is to solve the following geometry problem written in Bengali."
#         " Use the diagram given with the problem statement.\n\n"
#         f"Question: {problem}\n"
#         "Here is a diagram that shows a geometric figure.\n"
#         "Diagram: [see attached image]\n\n"
#         + _VP_REQUIREMENTS
#     )


# def _perception_visual_problem(problem: str, perception: str = "", **_) -> str:
#     """Prompt for Perception + Question mode (text description only, no image)."""
#     perception = perception or ""
#     return (
#         _VP_HEADER
#         + "Your task is to solve the following geometry problem written in Bengali."
#         " Use the description of the diagram given with the problem statement.\n\n"
#         f"Question: {problem}\n\n"
#         f"Description: {perception}\n\n"
#         + _VP_REQUIREMENTS_PERCEPTION
#     )


# def _diagram_perception_visual_problem(problem: str, perception: str = "", **_) -> str:
#     """Prompt for Diagram + Perception + Question mode (image + text description)."""
#     perception = perception or ""
#     return (
#         _VP_HEADER
#         + "Your task is to solve the following geometry problem written in Bengali."
#         " Use the diagram and the description of the diagram given with the problem statement.\n\n"
#         f"Question: {problem}\n"
#         f"Description: {perception}\n\n"
#         "Here is a diagram that shows a geometric figure.\n"
#         "Diagram: [see attached image]\n\n"
#         + _VP_REQUIREMENTS
#     )


# # ---------------------------------------------------------------------------
# # Registry: (question_type, prompt_type) -> builder function
# # ---------------------------------------------------------------------------
# _BUILDERS = {
#     # --- text-only question types ------------------------------------------
#     ("entailment",    "zero_shot"): _zero_shot_entailment,
#     ("entailment",    "cot"):       _cot_entailment,
#     ("entailment",    "bangla"):    _bangla_entailment,
#     ("mcq",           "zero_shot"): _zero_shot_mcq,
#     ("mcq",           "cot"):       _cot_mcq,
#     ("mcq",           "bangla"):    _bangla_mcq,
#     ("word_problem",  "zero_shot"): _zero_shot_word_problem,
#     ("word_problem",  "cot"):       _cot_word_problem,
#     ("word_problem",  "bangla"):    _bangla_word_problem,
#     # --- visual_problem: 3 distinct strategies (all CoT) -------------------
#     ("visual_problem", "diagram"):            _diagram_visual_problem,
#     ("visual_problem", "perception"):         _perception_visual_problem,
#     ("visual_problem", "diagram_perception"): _diagram_perception_visual_problem,
# }

# QUESTION_TYPES = ("entailment", "mcq", "word_problem", "visual_problem")

# # Prompt types valid for each question type.
# # run_experiment.py uses this to restrict --prompts to the correct set.
# PROMPT_TYPES_BY_QUESTION_TYPE = {
#     "entailment":    ("zero_shot", "cot", "bangla"),
#     "mcq":           ("zero_shot", "cot", "bangla"),
#     "word_problem":  ("zero_shot", "cot", "bangla"),
#     "visual_problem": ("diagram", "perception", "diagram_perception"),
# }

# # Flat union used wherever a single list is needed (e.g. argparse choices).
# PROMPT_TYPES = tuple(dict.fromkeys(
#     pt for pts in PROMPT_TYPES_BY_QUESTION_TYPE.values() for pt in pts
# ))


# def build_prompt(
#     question_type: str,
#     prompt_type: str,
#     problem: str,
#     options: Optional[dict] = None,
#     perception: str = "",
# ) -> str:
#     key = (question_type, prompt_type)
#     if key not in _BUILDERS:
#         valid = PROMPT_TYPES_BY_QUESTION_TYPE.get(question_type, ())
#         raise ValueError(
#             f"No prompt builder for question_type={question_type!r}, "
#             f"prompt_type={prompt_type!r}. "
#             f"Valid prompt types for {question_type!r}: {valid}."
#         )
#     return _BUILDERS[key](problem=problem, options=options or {}, perception=perception)


# def build_messages(
#     question_type: str,
#     prompt_type: str,
#     problem: str,
#     options: Optional[dict] = None,
#     image=None,
#     perception: str = "",
# ) -> list:
#     """Returns the chat-template ``messages`` list.

#     Parameters
#     ----------
#     image : PIL.Image or None
#         Required for visual_problem prompt_types ``diagram`` and
#         ``diagram_perception``; ignored for all other types.
#     perception : str
#         The ``Perceptions`` column value from the dataset row.  Required for
#         visual_problem prompt_types ``perception`` and
#         ``diagram_perception``; ignored for all other types.
#     """
#     text = build_prompt(question_type, prompt_type, problem, options,
#                         perception=perception)
#     content = [{"type": "text", "text": text}]
#     # Images go before the text in the content list (standard multimodal convention).
#     if image is not None:
#         content.insert(0, {"type": "image", "image": image})
#     return [{"role": "user", "content": content}]




"""
Central prompt library -- ONE place to edit a prompt, instead of editing
it inside 10 separate model scripts.
 
Supports:
    question_type : "entailment" | "mcq" | "word_problem" | "visual_problem"
    text prompts  : zero_shot | cot | bangla | bangla_reasoning
    visual prompts: diagram | perception | diagram_perception, each with
                    no suffix (English CoT), _zs, _bangla or _bangla_reasoning
 
Usage:
    from common.prompts import build_prompt
    text = build_prompt("mcq", "cot", problem="...", options={"A": "...", "B": "...", "C": "...", "D": "..."})
    text = build_prompt("entailment", "zero_shot", problem="...")
    text = build_prompt("word_problem", "bangla", problem="...")
    text = build_prompt("visual_problem", "diagram", problem="...")
    text = build_prompt("visual_problem", "perception", problem="...", perception="...")
    text = build_prompt("visual_problem", "diagram_perception", problem="...", perception="...")
 
For visual_problem the caller also controls the image:
    build_messages("visual_problem", "diagram", problem, image=pil_img)
    build_messages("visual_problem", "perception", problem, perception="...")
    build_messages("visual_problem", "diagram_perception", problem, perception="...", image=pil_img)
 
PROMPT_TYPES_BY_QUESTION_TYPE maps each question type to the prompt_type
strings that apply to it.  run_experiment.py uses this to validate --prompts.
"""
 
from functools import partial
from typing import Optional
 
 
def _format_options(options: dict) -> str:
    """options = {'A': '...', 'B': '...', 'C': '...', 'D': '...'}"""
    return "\n".join(f"{key}){value}" for key, value in options.items())
 
 
# ---------------------------------------------------------------------------
# ZERO-SHOT (English instructions, "answer only, no reasoning")
# ---------------------------------------------------------------------------
def _zero_shot_entailment(problem: str, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding "
        "Bengali mathematical terminology and expressing answers clearly in "
        "English.Your task is to verify whether the following geometry statement "
        "written in Bengali is True or False.\n"
        f"Statement:{problem}\n"
        "Requirements:\n\n"
        "* Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "* Evaluate the statement using appropriate geometry concepts.\n"
        "* Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
        "* Provide only the correct option\n\n"
        "Use exactly the following output format:\n"
        "Answer: {True/False}"
    )
 
 
def _zero_shot_mcq(problem: str, options: dict, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding "
        "Bengali mathematical terminology and expressing answers clearly in "
        "English.Your task is to solve the following multiple-choice geometry "
        "problem written in Bengali and select the correct option.\n\n"
        f"Question: {problem}\n\n"
        "Options:\n"
        f"{_format_options(options)}\n\n"
        "Requirements:\n"
        "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "- Use the appropriate geometric concepts, theorems, and calculations internally.\n"
        "- Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
        "- Provide only the correct option\n\n"
        "Use exactly the following output format:\n"
        "Answer: {answer option}"
    )
 
 
def _zero_shot_word_problem(problem: str, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding "
        "Bengali mathematical terminology and expressing answers clearly in "
        "English.\n\n"
        "Your task is to solve the following geometry problem written in Bengali "
        "and provide the final answer in English.\n\n"
        f"Question: {problem}\n\n"
        "Requirements:\n"
        "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "- Use the appropriate geometric concepts, theorems, and calculations internally.\n"
        "- Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
        "- Provide only the final answer.\n\n"
        "Use exactly the following output format:\n"
        "Answer: {answer}"
    )
 
 
# ---------------------------------------------------------------------------
# ENGLISH CoT ("Let's think step by step", reasoning shown)
# ---------------------------------------------------------------------------
def _cot_entailment(problem: str, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
        "terminology and expressing answers clearly in English.\n"
        "Your task is to verify whether the following geometry statement written in Bengali is True\n"
        "or False.\n\n"
        f"Question: {problem}\n\n"
        "Requirements:\n"
        "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "- Reason step by step using appropriate geometry concepts to evaluate the statement's validity.\n"
        "- Show your reasoning explicitly before giving the final answer.\n\n"
        "Let's think step by step.\n\n"
        "Use exactly the following output format:\n\n"
        "Reasoning: {step-by-step reasoning}\n"
        "Answer: {True/False}"
    )
 
 
def _cot_mcq(problem: str, options: dict, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
        "terminology and expressing answers clearly in English.\n"
        "Your task is to solve the following multiple-choice geometry problem written in Bengali and\n"
        "select the correct option.\n\n"
        f"Question: {problem}\n\n"
        "Options:\n"
        f"{_format_options(options)}\n\n"
        "Requirements:\n"
        "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "- Think through step by step using relevant geometric concepts and theorems "
        "before deciding.\n"
        "- Show your reasoning explicitly before giving the final answer.\n\n"
        "Let's think step by step.\n\n"
        "Use exactly the following output format:\n\n"
        "Reasoning: {step-by-step reasoning}\n"
        "Answer: {answer option}"
    )
 
 
def _cot_word_problem(problem: str, **_) -> str:
    return (
        "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
        "terminology and expressing answers clearly in English.\n"
        "Your task is to solve the following geometry problem written in Bengali and provide the\n"
        "final answer in English.\n\n"
        f"Question: {problem}\n\n"
        "Requirements:\n"
        "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
        "- Think through the problem step by step: identify given information, relevant geometric\n"
        "concepts/theorems, and perform calculations sequentially.\n"
        "- Show your reasoning explicitly before giving the final answer.\n\n"
        "Let's think step by step.\n\n"
        "Use exactly the following output format:\n\n"
        "Reasoning: {step-by-step reasoning}\n"
        "Answer: {answer}"
    )
 
 
# ---------------------------------------------------------------------------
# BANGLA CoT (prompt itself in Bangla, reasoning shown)
# ---------------------------------------------------------------------------
# Reuse the standard Bangla task instructions and inputs. Only the new
# conditions explicitly constrain the explanation language and answer format.
_BN_REASONING_FORMAT = (
    "সমাধানের সব ধাপ ও ব্যাখ্যা অবশ্যই বাংলায় লিখবে। "
    "{instruction}\n\n"
    "উত্তর ঠিক এইভাবে লিখবে:\n"
    "Reasoning: {{step-by-step reasoning in Bangla}}\n\n"
    "Answer: {{{answer}}}"
)
_BN_REASONING_ANSWER = _BN_REASONING_FORMAT.format(
    instruction="শুধু শেষ উত্তরটি ইংরেজিতে দেবে।", answer="answer")
_BN_REASONING_MCQ = _BN_REASONING_FORMAT.format(
    instruction="শেষ উত্তরে শুধু সঠিক অপশনের অক্ষর (A, B, C অথবা D) লিখবে।",
    answer="A/B/C/D")
_BN_REASONING_SV = _BN_REASONING_FORMAT.format(
    instruction="বক্তব্যটি সত্য হলে True এবং মিথ্যা হলে False লিখবে।",
    answer="True/False")


def _bangla_entailment(problem: str, *, bangla_reasoning=False, **_) -> str:
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির বক্তব্যটি সত্য নাকি মিথ্যা তা যাচাই করা।\n"
        f"প্রশ্ন: {problem}\n"
        "শর্ত:\n\n"
        "* বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "* প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করে ধাপে ধাপে চিন্তা করে বক্তব্যটি সঠিক কি না নির্ধারণ করো।\n"
        "* শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n\n"
        + (_BN_REASONING_SV if bangla_reasoning else
           "উত্তর ঠিক এইভাবে লিখবে:\n"
           "Reasoning: {step-by-step reasoning}\n\n"
           "Answer: {answer option}")
    )
 
 
def _bangla_mcq(problem: str, options: dict, *, bangla_reasoning=False, **_) -> str:
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা বহুনির্বাচনী জ্যামিতির প্রশ্নটি সমাধান করে সঠিক অপশনটি বেছে নেওয়া।\n\n"
        f"প্রশ্ন: {problem}\n\n"
        "অপশন:\n"
        f"{_format_options(options)}\n\n"
        "শর্ত:\n\n"
        "- বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "- প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
        "- শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত অপশনটি দেবে।\n\n"
        + (_BN_REASONING_MCQ if bangla_reasoning else
           "উত্তর ঠিক এইভাবে লিখবে:\n\n"
           "Reasoning: {step-by-step reasoning}\n\n"
           "Answer: {answer option}")
    )
 
 
def _bangla_word_problem(problem: str, *, bangla_reasoning=False, **_) -> str:
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির সমস্যাটি সমাধান করা এবং শেষ উত্তরটি ইংরেজিতে দেওয়া।\n\n"
        f"প্রশ্ন: {problem}\n\n"
        "শর্ত:\n\n"
        "- বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "- প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
        "- শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n"
        + (_BN_REASONING_ANSWER if bangla_reasoning else
           "উত্তর ঠিক এইভাবে লিখবে:\n\n"
           "Reasoning: {step-by-step reasoning}\n\n"
           "Answer: {answer}")
    )
 
 
# ---------------------------------------------------------------------------
# VISUAL PROBLEM — three distinct prompt strategies
#
#   diagram            : image passed to the model; text prompt references diagram
#   perception         : no image; text prompt includes the Perceptions description
#   diagram_perception : image + Perceptions description both provided
#
# All three are CoT (show reasoning) because visual problems always benefit
# from explicit step-by-step reasoning.
# ---------------------------------------------------------------------------
 
_VP_HEADER = (
    "You are a bilingual geometry expert capable of accurately understanding Bengali mathematical\n"
    "terminology and expressing answers clearly in English.\n"
)
 
_VP_REQUIREMENTS = (
    "Requirements:\n\n"
    "- Analyze the image carefully to understand all geometric relationships and constraints\n"
    "  (points, angles, lengths, labels).\n"
    "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
    "- Reason step by step, combining visual and textual information to reach the answer.\n"
    "- Show your reasoning explicitly before giving the final answer.\n\n"
    "Let's think step by step.\n\n"
    "Use exactly the following output format:\n\n"
    "Reasoning: {step-by-step reasoning}\n"
    "Answer: {answer}"
)
 
_VP_REQUIREMENTS_PERCEPTION = (
    "Requirements:\n\n"
    "- Analyze the description carefully to understand all geometric relationships and constraints\n"
    "  (points, angles, lengths, labels).\n"
    "- Interpret the Bengali mathematical language and geometry terminology accurately.\n"
    "- Reason step by step, combining the description and textual information to reach the answer.\n"
    "- Show your reasoning explicitly before giving the final answer.\n\n"
    "Let's think step by step.\n\n"
    "Use exactly the following output format:\n\n"
    "Reasoning: {step-by-step reasoning}\n"
    "Answer: {answer}"
)
 
 
def _diagram_visual_problem(problem: str, **_) -> str:
    """Prompt for Diagram + Question mode (image is injected separately by build_messages)."""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n"
        "Here is a diagram that shows a geometric figure.\n"
        "Diagram: [see attached image]\n\n"
        + _VP_REQUIREMENTS
    )
 
 
def _perception_visual_problem(problem: str, perception: str = "", **_) -> str:
    """Prompt for Perception + Question mode (text description only, no image)."""
    perception = perception or ""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the description of the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n\n"
        f"Description: {perception}\n\n"
        + _VP_REQUIREMENTS_PERCEPTION
    )
 
 
def _diagram_perception_visual_problem(problem: str, perception: str = "", **_) -> str:
    """Prompt for Diagram + Perception + Question mode (image + text description). [CoT]"""
    perception = perception or ""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the diagram and the description of the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n"
        f"Description: {perception}\n\n"
        "Here is a diagram that shows a geometric figure.\n"
        "Diagram: [see attached image]\n\n"
        + _VP_REQUIREMENTS
    )
 
 
# ---------------------------------------------------------------------------
# VISUAL PROBLEM — ZERO-SHOT variants (answer only, no reasoning shown)
#
#   diagram_zs            : image passed to model; answer only
#   perception_zs         : text description only; answer only
#   diagram_perception_zs : image + description; answer only
# ---------------------------------------------------------------------------
 
_VP_REQUIREMENTS_ZS = (
    "Requirements:\n\n"
    "* Analyze the image carefully to understand all geometric relationships and constraints"
    "  (points, angles, lengths, labels).\n"
    "* Interpret the Bengali mathematical language and geometry terminology accurately.\n"
    "* Use the appropriate geometric concepts, theorems, and calculations internally.\n"
    "* Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
    "* Provide only the final answer.\n\n"
    "Use exactly the following output format:\n\n"
    "Answer: {answer}"
)
 
_VP_REQUIREMENTS_PERCEPTION_ZS = (
    "Requirements:\n\n"
    "* Analyze the given description carefully to understand all geometric relationships and constraints"
    "  (points, angles, lengths, labels).\n"
    "* Interpret the Bengali mathematical language and geometry terminology accurately.\n"
    "* Use the appropriate geometric concepts, theorems, and calculations internally.\n"
    "* Do NOT provide step-by-step reasoning, explanations, or intermediate calculations in final output.\n"
    "* Provide only the final answer.\n\n"
    "Use exactly the following output format:\n\n"
    "Answer: {answer}"
)
 
 
def _diagram_zs_visual_problem(problem: str, **_) -> str:
    """Zero-shot prompt for Diagram + Question mode (image injected separately)."""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n"
        "Here is a diagram that shows a geometric figure.\n"
        "Diagram: [see attached image]\n\n"
        + _VP_REQUIREMENTS_ZS
    )
 
 
def _perception_zs_visual_problem(problem: str, perception: str = "", **_) -> str:
    """Zero-shot prompt for Perception + Question mode (text description only, no image)."""
    perception = perception or ""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the description of the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n\n"
        f"Description: {perception}\n\n"
        + _VP_REQUIREMENTS_PERCEPTION_ZS
    )
 
 
def _diagram_perception_zs_visual_problem(problem: str, perception: str = "", **_) -> str:
    """Zero-shot prompt for Diagram + Perception + Question mode (image + text description)."""
    perception = perception or ""
    return (
        _VP_HEADER
        + "Your task is to solve the following geometry problem written in Bengali."
        " Use the diagram and the description of the diagram given with the problem statement.\n\n"
        f"Question: {problem}\n"
        f"Description: {perception}\n\n"
        "Here is a diagram that shows a geometric figure.\n"
        "Diagram: [see attached image]\n\n"
        + _VP_REQUIREMENTS_ZS
    )
 
 
# ---------------------------------------------------------------------------
# VISUAL PROBLEM — BANGLA CoT variants
# (prompt instruction text written in Bengali; reasoning shown)
#
#   diagram_bangla            : image + Bengali instructions; CoT
#   perception_bangla         : text description + Bengali instructions; CoT
#   diagram_perception_bangla : image + description + Bengali instructions; CoT
# ---------------------------------------------------------------------------
 
_VP_BANGLA_FOOTER = (
    "উত্তর ঠিক এইভাবে লিখবে:\n\n"
    "Reasoning: {step-by-step reasoning}\n\n"
    "Answer: {answer}"
)
 
 
def _diagram_bangla_visual_problem(problem: str, **_) -> str:
    """Bangla CoT prompt for Diagram + Question mode (image injected separately)."""
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির সমস্যাটি সমাধান করা এবং শেষ উত্তরটি ইংরেজিতে দেওয়া।"
        "প্রশ্নের সঙ্গে ছবি বা চিত্র দেওয়া, ছবিটি ভালোভাবে দেখে সেখানে থাকা জ্যামিতিক সম্পর্ক ও তথ্য "
        "বুঝে সমস্যাটি সমাধান করবে।\n"
        f"প্রশ্ন: {problem}\n"
        "চিত্র: [সংযুক্ত ছবি দেখুন]\n\n"
        "শর্ত:\n"
        "বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
        "ছবিতে দেওয়া সব গুরুত্বপূর্ণ তথ্য ভালোভাবে বিশ্লেষণ করবে।\n"
        "শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n"
        + _VP_BANGLA_FOOTER
    )
 
 
def _perception_bangla_visual_problem(problem: str, perception: str = "", *, bangla_reasoning=False, **_) -> str:
    """Bangla CoT prompt for Perception + Question mode (text description only)."""
    perception = perception or ""
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির সমস্যাটি সমাধান করা এবং শেষ উত্তরটি ইংরেজিতে দেওয়া।"
        "প্রশ্নের সঙ্গে চিত্রের বর্ণনা দেওয়া , চিত্রের বর্ণনা ভালোভাবে দেখে সেখানে থাকা জ্যামিতিক সম্পর্ক "
        "ও তথ্য বুঝে সমস্যাটি সমাধান করবে।\n"
        f"প্রশ্ন: {problem}\n"
        f"বর্ণনা: {perception}\n\n"
        "শর্ত:\n"
        "বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
        "চিত্রের বর্ণনাতে দেওয়া সব গুরুত্বপূর্ণ তথ্য ভালোভাবে বিশ্লেষণ করবে।\n"
        "শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n"
        + (_BN_REASONING_ANSWER if bangla_reasoning else _VP_BANGLA_FOOTER)
    )
 
 
def _diagram_perception_bangla_visual_problem(problem: str, perception: str = "", *, bangla_reasoning=False, **_) -> str:
    """Bangla CoT prompt for Diagram + Perception + Question mode (image + text description)."""
    perception = perception or ""
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির সমস্যাটি সমাধান করা এবং শেষ উত্তরটি ইংরেজিতে দেওয়া।"
        "প্রশ্নের সঙ্গে ছবি বা চিত্র ও চিত্রের বর্ণনা দেওয়া ,চিত্র ও চিত্রের বর্ণনা ভালোভাবে দেখে সেখানে "
        "থাকা জ্যামিতিক সম্পর্ক ও তথ্য বুঝে সমস্যাটি সমাধান করবে।\n"
        f"প্রশ্ন: {problem}\n"
        f"বর্ণনা: {perception}\n"
        "চিত্র: [সংযুক্ত ছবি দেখুন]\n\n"
        "শর্ত:\n"
        "বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
        "ছবি ও ছবির বর্ণনাতে দেওয়া সব গুরুত্বপূর্ণ তথ্য ভালোভাবে বিশ্লেষণ করবে।\n"
        "শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n"
        + (_BN_REASONING_ANSWER if bangla_reasoning else _VP_BANGLA_FOOTER)
    )
 
 

# ---------------------------------------------------------------------------
# VISUAL PROBLEM — BANGLA REASONING variant (for human evaluation)
#
#   diagram_bangla_reasoning : image + Bengali instructions; the model must write
#                              ALL reasoning steps in Bangla and only the final
#                              answer in English.
# ---------------------------------------------------------------------------

def _diagram_bangla_reasoning_visual_problem(problem: str, **_) -> str:
    """Bangla-reasoning CoT prompt for Diagram + Question mode (image injected separately)."""
    return (
        "তুমি বাংলা ও ইংরেজি দুই ভাষায় দক্ষ একজন জ্যামিতি বিশেষজ্ঞ। বাংলা গণিতের শব্দ ও জ্যামিতির পরিভাষা "
        "সঠিকভাবে বুঝে সমস্যার সমাধান করবে।\n"
        "তোমার কাজ হলো নিচে দেওয়া বাংলা জ্যামিতির সমস্যাটি সমাধান কর। সমাধানের সব ধাপ ও ব্যাখ্যা অবশ্যই "
        "বাংলায় লিখবে, শুধু শেষ উত্তরটি ইংরেজিতে দেবে।\n"
        f"প্রশ্ন: {problem}\n"
        "যদি প্রশ্নের সঙ্গে কোনো ছবি বা চিত্র দেওয়া থাকে, তাহলে ছবিটি ভালোভাবে দেখে সেখানে থাকা জ্যামিতিক "
        "সম্পর্ক ও তথ্য বুঝে সমস্যাটি সমাধান করবে।\n"
        "চিত্র: [সংযুক্ত ছবি দেখুন]\n"
        "শর্ত:\n\n"
        "* বাংলা গণিতের ভাষা ও জ্যামিতির শব্দগুলো সঠিকভাবে বুঝতে হবে।\n"
        "* প্রয়োজন অনুযায়ী জ্যামিতির সূত্র, নিয়ম ও উপপাদ্য ব্যবহার করবে।\n"
        "* ছবিতে দেওয়া সব গুরুত্বপূর্ণ তথ্য ভালোভাবে বিশ্লেষণ করবে।\n"
        "* শেষ উত্তর দেওয়ার আগে কীভাবে সমাধান করেছ, তা সহজভাবে ধাপে ধাপে দেখাবে এবং চূড়ান্ত উত্তরটি দেবে।\n\n\n"
        "উত্তর ঠিক এইভাবে লিখবে:\n"
        "Reasoning: {step-by-step reasoning in Bangla}\n\n"
        "Answer: {answer}"
    )

# ---------------------------------------------------------------------------
# Registry: (question_type, prompt_type) -> builder function
# ---------------------------------------------------------------------------
_BUILDERS = {
    # --- text-only question types ------------------------------------------
    ("entailment",    "zero_shot"): _zero_shot_entailment,
    ("entailment",    "cot"):       _cot_entailment,
    ("entailment",    "bangla"):    _bangla_entailment,
    ("mcq",           "zero_shot"): _zero_shot_mcq,
    ("mcq",           "cot"):       _cot_mcq,
    ("mcq",           "bangla"):    _bangla_mcq,
    ("word_problem",  "zero_shot"): _zero_shot_word_problem,
    ("word_problem",  "cot"):       _cot_word_problem,
    ("word_problem",  "bangla"):    _bangla_word_problem,
    ("entailment", "bangla_reasoning"): partial(_bangla_entailment, bangla_reasoning=True),
    ("mcq", "bangla_reasoning"): partial(_bangla_mcq, bangla_reasoning=True),
    ("word_problem", "bangla_reasoning"): partial(_bangla_word_problem, bangla_reasoning=True),
    # --- visual_problem: 3 English-CoT strategies --------------------------
    ("visual_problem", "diagram"):            _diagram_visual_problem,
    ("visual_problem", "perception"):         _perception_visual_problem,
    ("visual_problem", "diagram_perception"): _diagram_perception_visual_problem,
    # --- visual_problem: 3 zero-shot strategies ----------------------------
    ("visual_problem", "diagram_zs"):            _diagram_zs_visual_problem,
    ("visual_problem", "perception_zs"):         _perception_zs_visual_problem,
    ("visual_problem", "diagram_perception_zs"): _diagram_perception_zs_visual_problem,
    # # --- visual_problem: 3 Bangla CoT strategies ---------------------------
    ("visual_problem", "diagram_bangla"):            _diagram_bangla_visual_problem,
    ("visual_problem", "perception_bangla"):         _perception_bangla_visual_problem,
    ("visual_problem", "diagram_perception_bangla"): _diagram_perception_bangla_visual_problem,
    # --- visual_problem: Bangla-reasoning strategy (human evaluation) -----
    ("visual_problem", "diagram_bangla_reasoning"): _diagram_bangla_reasoning_visual_problem,
    ("visual_problem", "perception_bangla_reasoning"): partial(
        _perception_bangla_visual_problem, bangla_reasoning=True),
    ("visual_problem", "diagram_perception_bangla_reasoning"): partial(
        _diagram_perception_bangla_visual_problem, bangla_reasoning=True),
}
 
QUESTION_TYPES = ("entailment", "mcq", "word_problem", "visual_problem")
 
# Prompt types valid for each question type.
# run_experiment.py uses this to restrict --prompts to the correct set.
TEXT_PROMPTS = ("zero_shot", "cot", "bangla", "bangla_reasoning")
VISUAL_BANGLA_REASONING = (
    "diagram_bangla_reasoning", "perception_bangla_reasoning",
    "diagram_perception_bangla_reasoning",
)
PROMPT_TYPES_BY_QUESTION_TYPE = {
    "entailment": TEXT_PROMPTS,
    "mcq": TEXT_PROMPTS,
    "word_problem": TEXT_PROMPTS,
    "visual_problem": (
        "diagram", "perception", "diagram_perception",
        "diagram_zs", "perception_zs", "diagram_perception_zs",
        "diagram_bangla", "perception_bangla", "diagram_perception_bangla",
        *VISUAL_BANGLA_REASONING,
    ),
}

# Flat union used wherever a single list is needed (e.g. argparse choices).
PROMPT_TYPES = tuple(dict.fromkeys(
    pt for pts in PROMPT_TYPES_BY_QUESTION_TYPE.values() for pt in pts
))
 
 
def build_prompt(
    question_type: str,
    prompt_type: str,
    problem: str,
    options: Optional[dict] = None,
    perception: str = "",
) -> str:
    key = (question_type, prompt_type)
    if key not in _BUILDERS:
        valid = PROMPT_TYPES_BY_QUESTION_TYPE.get(question_type, ())
        raise ValueError(
            f"No prompt builder for question_type={question_type!r}, "
            f"prompt_type={prompt_type!r}. "
            f"Valid prompt types for {question_type!r}: {valid}."
        )
    return _BUILDERS[key](problem=problem, options=options or {}, perception=perception)
 
 
def build_messages(
    question_type: str,
    prompt_type: str,
    problem: str,
    options: Optional[dict] = None,
    image=None,
    perception: str = "",
) -> list:
    """Returns the chat-template ``messages`` list.
 
    Parameters
    ----------
    image : PIL.Image or None
        Pass a PIL image for visual_problem prompt_types that include a
        diagram: ``diagram``, ``diagram_perception``,
        ``diagram_zs``, ``diagram_perception_zs``,
        and the corresponding _bangla and _bangla_reasoning variants.
        Ignored for all other types.
    perception : str
        The ``Perceptions`` column value from the dataset row.
        Required for visual_problem prompt_types that include a description:
        ``perception``, ``diagram_perception``,
        ``perception_zs``, ``diagram_perception_zs``,
        and the corresponding _bangla and _bangla_reasoning variants.
        Ignored for all other types.
    """
    text = build_prompt(question_type, prompt_type, problem, options,
                        perception=perception)
    content = [{"type": "text", "text": text}]
    # Images go before the text in the content list (standard multimodal convention).
    if image is not None:
        content.insert(0, {"type": "image", "image": image})
    return [{"role": "user", "content": content}]