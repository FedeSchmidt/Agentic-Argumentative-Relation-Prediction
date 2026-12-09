"""
Skills module — argumentative quality evaluation.

Exposes three high-level evaluation functions, one per quality dimension:
- eval_cogency
- eval_reasonableness
- eval_effectiveness

JEV-based variants (non-generative structured-choice model) are also exposed:
- JevBaseQualitySkill / JevCogencySkill / JevReasonablenessSkill / JevEffectivenessSkill
- eval_jev_cogency / eval_jev_reasonableness / eval_jev_effectiveness
"""

from .quality_skills import (
    eval_cogency,
    eval_reasonableness,
    eval_effectiveness,
    CogencySkill,
    ReasonablenessSkill,
    EffectivenessSkill,
)
from .jev_quality_skills import (
    eval_jev_cogency,
    eval_jev_reasonableness,
    eval_jev_effectiveness,
    JevCogencySkill,
    JevReasonablenessSkill,
    JevEffectivenessSkill,
)
from .jev_base import JevBaseQualitySkill
from .base import BaseQualitySkill, QualityEvaluation

__all__ = [
    # Dataclass
    "QualityEvaluation",
    # Base classes
    "BaseQualitySkill",
    "JevBaseQualitySkill",
    # LLM-based concrete classes (useful for custom instantiation)
    "CogencySkill",
    "ReasonablenessSkill",
    "EffectivenessSkill",
    # JEV-based concrete classes (useful for custom instantiation)
    "JevCogencySkill",
    "JevReasonablenessSkill",
    "JevEffectivenessSkill",
    # Factory convenience functions
    "eval_cogency",
    "eval_reasonableness",
    "eval_effectiveness",
    "eval_jev_cogency",
    "eval_jev_reasonableness",
    "eval_jev_effectiveness",
]