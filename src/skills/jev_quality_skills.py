"""
Concrete implementations of argumentative quality skills backed by the JEV model
(typesafe/jev-*, non-generative structured-choice model).

Each skill inherits from JevBaseQualitySkill and defines the ``questions``
payload (instructions + criteria mapping "high"/"low") for its quality dimension.
"""

from typing import Optional

from .base import QualityEvaluation
from .jev_base import JevBaseQualitySkill


class JevCogencySkill(JevBaseQualitySkill):
    """
    Evaluates the **cogency** of an argument with JEV:
    whether the premises are acceptable and provide sufficient support for the conclusion.
    """

    skill_name: str = "cogency"

    _PROMPT_TEMPLATES = {"definition", "questions"}

    _DEFINITION = (
        "Cogency: An argument should be seen as cogent if it has individually "
        "acceptable premises that are relevant to the argument's conclusion and "
        "that are sufficient to draw the conclusion."
    )

    # Las preguntas se añaden solo como andamiaje extra (cuando prompt_style == "questions")
    _GUIDING_QUESTIONS = """To facilitate the evaluation, consider the following questions:
1. Are the justifications for the argument acceptable/believable?
2. Are the justifications relevant to the author's point?
3. Do the justifications provide enough support to draw a conclusion?"""

    def __init__(self, prompt_style: str = "definition", **kwargs):
        """
        :param prompt_style: 'definition' para la definición formal ARG,
                             'questions' para la rúbrica guiada por preguntas.
        """
        if prompt_style not in self._PROMPT_TEMPLATES:
            raise ValueError(f"Unknown prompt_style '{prompt_style}'. Must be one of: {list(self._PROMPT_TEMPLATES)}")
        super().__init__(prompt_style=prompt_style, **kwargs)

    def _build_questions(self, text: str, topic: Optional[str] = None) -> dict:
        instructions = (
            "Classify the cogency of the argument as either High or Low "
            "according to the definition below."
        )
        # Si el setting es 'questions', sumamos el bloque de preguntas
        if self.prompt_style == "questions":
            instructions += f"\n\n{self._GUIDING_QUESTIONS}"

        return {
            self.question_key: {
                "type": "choice",
                "instructions": instructions,
                "criteria": {
                    "high": f"The argument IS cogent: {self._DEFINITION}",
                    "low": f"The argument is NOT cogent: {self._DEFINITION}",
                },
            }
        }


class JevReasonablenessSkill(JevBaseQualitySkill):
    """
    Evaluates the **reasonableness** of an argument with JEV:
    whether it respects dialectical norms, considers counterarguments, and avoids fallacies.
    """

    skill_name: str = "reasonableness"

    _PROMPT_TEMPLATES = {"definition", "questions"}

    _DEFINITION = (
        "Reasonableness: Argumentation is reasonable if it contributes to the "
        "issue's resolution in a sufficient way that is acceptable to the target "
        "audience. Consider that the target audience is a general public of "
        "rational, open-minded individuals, and free from extreme bias."
    )

    # Las preguntas se añaden solo como andamiaje extra (cuando prompt_style == "questions")
    _GUIDING_QUESTIONS = """To facilitate the evaluation, consider the following questions:
1. Would the target audience accept the argument and the way it is stated?
2. Does the argument contribute to the resolution of the given issue?
3. Does the argument address and adequately rebut counterarguments?"""

    def __init__(self, prompt_style: str = "definition", **kwargs):
        """
        :param prompt_style: 'definition' para la definición formal ARG,
                             'questions' para la rúbrica guiada por preguntas.
        """
        if prompt_style not in self._PROMPT_TEMPLATES:
            raise ValueError(f"Unknown prompt_style '{prompt_style}'. Must be one of: {list(self._PROMPT_TEMPLATES)}")
        super().__init__(prompt_style=prompt_style, **kwargs)

    def _build_questions(self, text: str, topic: Optional[str] = None) -> dict:
        instructions = (
            "Classify the reasonableness of the argument as either High or Low "
            "according to the definition below."
        )
        # Si el setting es 'questions', sumamos el bloque de preguntas
        if self.prompt_style == "questions":
            instructions += f"\n\n{self._GUIDING_QUESTIONS}"

        return {
            self.question_key: {
                "type": "choice",
                "instructions": instructions,
                "criteria": {
                    "high": f"The argument IS reasonable: {self._DEFINITION}",
                    "low": f"The argument is NOT reasonable: {self._DEFINITION}",
                },
            }
        }


class JevEffectivenessSkill(JevBaseQualitySkill):
    """
    Evaluates the **effectiveness** of an argument with JEV:
    how persuasive or rhetorically impactful it is for its intended audience.
    """

    skill_name: str = "effectiveness"

    _PROMPT_TEMPLATES = {"definition", "questions"}

    _DEFINITION = (
        "Effectiveness: Argumentation is effective if it persuades the target "
        "audience of (or corroborates agreement with) the author's stance on the "
        "issue. Consider that the target audience is a general public of rational, "
        "open-minded individuals, and free from extreme bias."
    )

    # Las preguntas se añaden solo como andamiaje extra (cuando prompt_style == "questions")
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
        if prompt_style not in self._PROMPT_TEMPLATES:
            raise ValueError(f"Unknown prompt_style '{prompt_style}'. Must be one of: {list(self._PROMPT_TEMPLATES)}")
        super().__init__(prompt_style=prompt_style, **kwargs)

    def _build_questions(self, text: str, topic: Optional[str] = None) -> dict:
        instructions = (
            "Classify the effectiveness of the argument as either High or Low "
            "according to the definition below."
        )
        # Si el setting es 'questions', sumamos el bloque de preguntas
        if self.prompt_style == "questions":
            instructions += f"\n\n{self._GUIDING_QUESTIONS}"

        return {
            self.question_key: {
                "type": "choice",
                "instructions": instructions,
                "criteria": {
                    "high": f"The argument IS effective: {self._DEFINITION}",
                    "low": f"The argument is NOT effective: {self._DEFINITION}",
                },
            }
        }


# Convenience factory shortcuts
def eval_jev_cogency(text: str, topic: Optional[str] = None, **kwargs) -> QualityEvaluation:
    """Shorthand to evaluate cogency of *text* with a JEV model."""
    return JevCogencySkill(**kwargs)(text, topic)


def eval_jev_reasonableness(text: str, topic: Optional[str] = None, **kwargs) -> QualityEvaluation:
    """Shorthand to evaluate reasonableness of *text* with a JEV model."""
    return JevReasonablenessSkill(**kwargs)(text, topic)


def eval_jev_effectiveness(text: str, topic: Optional[str] = None, **kwargs) -> QualityEvaluation:
    """Shorthand to evaluate effectiveness of *text* with a JEV model."""
    return JevEffectivenessSkill(**kwargs)(text, topic)