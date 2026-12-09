"""
Concrete implementations of argumentative quality skills.

Each skill inherits from BaseQualitySkill and defines its own few-shot prompt
template for the corresponding quality dimension.
"""

from typing import Optional

from .base import BaseQualitySkill, QualityEvaluation


class CogencySkill(BaseQualitySkill):
    """
    Evaluates the **cogency** of an argument:
    whether the premises are acceptable and provide sufficient support for the conclusion.
    """

    _PROMPT_TEMPLATES = {"definition", "questions"}

    skill_name: str = "cogency"

    # La definición base es fija para todos los settings
    _DEFINITION = "Cogency: An argument should be seen as cogent if it has individually acceptable premises that are relevant to the argument's conclusion and that are sufficient to draw the conclusion."

    # Las preguntas se añaden solo como andamiaje extra
    _GUIDING_QUESTIONS = """To facilitate the evaluation, consider the following questions:
1. Are the justifications for the argument acceptable/believable?
2. Are the justifications relevant to the author's point?
3. Do the justifications provide enough support to draw a conclusion?"""

    def __init__(self, prompt_style: str = "definition", **kwargs):
        """
        :param prompt_style: 'definition' para la definición formal ARG,
                             'questions' para la rúbrica guiada por preguntas.
        """
        super().__init__(**kwargs)
        
        if prompt_style not in self._PROMPT_TEMPLATES:
            raise ValueError(f"Unknown prompt_style '{prompt_style}'. Must be one of: {list(self._PROMPT_TEMPLATES.keys())}")
            
        self.prompt_style = prompt_style

    def _build_prompt(self, text: str, topic: Optional[str] = None) -> str:
        # 1. Header y definición formal (siempre presente)
        prompt = (
            "You are an expert in argumentation theory and argument mining. Evaluate the argument below according to the following definition:\n\n"
            f"{self._DEFINITION}\n\n"
        )

        # 2. Si el setting es 'questions', sumamos el bloque de preguntas
        if self.prompt_style == "questions":
            prompt += f"{self._GUIDING_QUESTIONS}\n\n"
        
        if topic:
            prompt += f"""Topic: {topic}\n"""

        prompt += f"""Argument:
{text}

Based on the definition above, classify the cogency of the argument as either High or Low.
You must respond ONLY with exactly one of the labels (High or Low) and nothing else.

Label:"""

        return prompt


class ReasonablenessSkill(BaseQualitySkill):
    """
    Evaluates the **reasonableness** of an argument:
    whether it respects dialectical norms, considers counterarguments, and avoids fallacies.
    """

    skill_name: str = "reasonableness"

    _PROMPT_TEMPLATES = {"definition", "questions"}

    _DEFINITION = (
        "Reasonableness: Argumentation is reasonable if it contributes to the issue's resolution in a sufficient way that is acceptable to the target audience. \n"
        "Consider that the target audience is a general public of rational, open-minded individuals, and free from extreme bias."
    )

    _GUIDING_QUESTIONS = """To facilitate the evaluation, consider the following questions:
1. Would the target audience accept the argument and the way it is stated?
2. Does the argument contribute to the resolution of the given issue?
3. Does the argument address and adequately rebut counterarguments?"""

    def __init__(self, prompt_style: str = "definition", **kwargs):
        """
        :param prompt_style: 'definition' para la definición formal ARG,
                             'questions' para la rúbrica guiada por preguntas.
        """
        super().__init__(**kwargs)
        
        if prompt_style not in self._PROMPT_TEMPLATES:
            raise ValueError(f"Unknown prompt_style '{prompt_style}'. Must be one of: {list(self._PROMPT_TEMPLATES.keys())}")
            
        self.prompt_style = prompt_style

    def _build_prompt(self, text: str, topic: Optional[str] = None) -> str:
        prompt = (
            "You are an expert in argumentation theory and argument mining. Evaluate the argument below according to the following definition:\n\n"
            f"{self._DEFINITION}\n\n"
        )

        # 2. Si el setting es 'questions', sumamos el bloque de preguntas
        if self.prompt_style == "questions":
            prompt += f"{self._GUIDING_QUESTIONS}\n\n"

        if topic:
            prompt += f"""Topic: {topic}\n"""

        prompt += f"""Argument:
{text}

Based on the definition above, classify the reasonableness of the argument as either High or Low.
You must respond ONLY with exactly one of the labels (High or Low) and nothing else.

Label:"""

        return prompt


class EffectivenessSkill(BaseQualitySkill):
    """
    Evaluates the **effectiveness** of an argument:
    how persuasive or rhetorically impactful it is for its intended audience.
    """

    _PROMPT_TEMPLATES = {"definition", "questions"}

    skill_name: str = "effectiveness"

    _DEFINITION = (
        "Effectiveness: Argumentation is effective if it persuades the target audience of (or corroborates agreement with) the author's stance on the issue. \n"
        "Consider that the target audience is a general public of rational, open-minded individuals, and free from extreme bias."
    )

    _GUIDING_QUESTIONS = """To facilitate the evaluation, consider the following questions:
1. Is the author qualified to be making the argument?
2. Does the argument evoke emotions that make the audience more likely to agree  with the author?
3. Does the author's language make it easy for you to understand what they are  arguing for or against?
4. Is the author's argument and delivery appropriate for an online forum?
5. Did the author present their argument in an order that makes sense?"""

    def __init__(self, prompt_style: str = "definition", **kwargs):
        """
        :param prompt_style: 'definition' para la definición formal ARG,
                             'questions' para la rúbrica guiada por preguntas.
        """
        super().__init__(**kwargs)
        
        if prompt_style not in self._PROMPT_TEMPLATES:
            raise ValueError(f"Unknown prompt_style '{prompt_style}'. Must be one of: {list(self._PROMPT_TEMPLATES.keys())}")
            
        self.prompt_style = prompt_style

    def _build_prompt(self, text: str, topic: Optional[str] = None) -> str:
        prompt = (
            "You are an expert in argumentation theory and argument mining. Evaluate the argument below according to the following definition:\n\n"
            f"{self._DEFINITION}\n\n"
        )

        # 2. Si el setting es 'questions', sumamos el bloque de preguntas
        if self.prompt_style == "questions":
            prompt += f"{self._GUIDING_QUESTIONS}\n\n"

        if topic:
            prompt += f"""Topic: {topic}\n"""

        prompt += f"""Argument:
{text}

Based on the definition above, classify the effectiveness of the argument as either High or Low.
You must respond ONLY with exactly one of the labels (High or Low) and nothing else.

Label:"""

        return prompt


# Convenience factory shortcuts
def eval_cogency(text: str, topic: Optional[str] = None, **kwargs) -> QualityEvaluation:
    """Shorthand to evaluate cogency of *text*."""
    return CogencySkill(**kwargs)(text, topic)


def eval_reasonableness(text: str, topic: Optional[str] = None, **kwargs) -> QualityEvaluation:
    """Shorthand to evaluate reasonableness of *text*."""
    return ReasonablenessSkill(**kwargs)(text, topic)


def eval_effectiveness(text: str, topic: Optional[str] = None, **kwargs) -> QualityEvaluation:
    """Shorthand to evaluate effectiveness of *text*."""
    return EffectivenessSkill(**kwargs)(text, topic)