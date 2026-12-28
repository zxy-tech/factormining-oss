"""Platform-agnostic Template Intermediate Representation (IR).

Separates logical fields, canonical operators, parameters, and execution
semantics (time windows, missing values, cross-sectional ranking) from any
specific backtest platform (WorldQuant FASTEXPR, local vectorized engine, etc.).
"""

from .template_ir import (
    ExprNode,
    FieldRef,
    Literal,
    LogicalTemplate,
    MissingValuePolicy,
    OpCall,
    RankMethod,
    TemplateSemantics,
    UnsupportedSemanticError,
    WindowSpec,
    parse_fastexpr_to_ir,
)

__all__ = [
    "ExprNode",
    "FieldRef",
    "Literal",
    "LogicalTemplate",
    "MissingValuePolicy",
    "OpCall",
    "RankMethod",
    "TemplateSemantics",
    "UnsupportedSemanticError",
    "WindowSpec",
    "parse_fastexpr_to_ir",
]
