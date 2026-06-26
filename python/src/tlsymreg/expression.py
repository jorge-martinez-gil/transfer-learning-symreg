"""Gene -> expression encoding, parsing and evaluation.

Faithful Python port of the symbolic-expression machinery in Model.java /
Individual.java. See the repository docs for the full faithfulness notes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

OPERAND_SYMBOLS: List[str] = ["a", "b", "c", "d", "1", "0", "0.333", "0.666"]
OPERATOR_SYMBOLS: List[str] = ["+", "-", "*", "/", "m", "n", "p"]

_IS_OPERAND = [True, False, True, False, True, False, True, False,
               True, False, True, False, True, True, True]

GENE_COUNT = 15
DEFAULT = 0.5
_PRECEDENCE = {"+": 4, "-": 4, "*": 3, "/": 3, "p": 2, "m": 1, "n": 1}


class Expr:
    def evaluate(self) -> float:  # pragma: no cover
        raise NotImplementedError


@dataclass
class Num(Expr):
    value: float
    text: str = ""

    def evaluate(self) -> float:
        return self.value

    def __str__(self) -> str:
        return self.text or _fmt_num(self.value)


@dataclass
class Var(Expr):
    name: str

    def evaluate(self) -> float:  # pragma: no cover
        raise NotImplementedError("Cannot numerically evaluate a free variable")

    def __str__(self) -> str:
        return self.name


@dataclass
class BinOp(Expr):
    op: str
    left: Expr
    right: Expr

    def evaluate(self) -> float:
        a = self.left.evaluate()
        b = self.right.evaluate()
        if self.op == "+":
            return a + b
        if self.op == "-":
            return a - b
        if self.op == "*":
            return a * b
        if self.op == "/":
            return a / b
        if self.op == "m":
            return max(a, b)
        if self.op == "n":
            return min(a, b)
        if self.op == "p":
            return a ** int(b)
        raise ValueError(f"Unknown operator: {self.op}")


def _fmt_num(x: float) -> str:
    if x == int(x):
        return str(int(x))
    return repr(x)


def parse(token_string: str) -> Expr:
    operands: List[Expr] = []
    operators: List[str] = []
    after_operand = False
    i = 0
    n = len(token_string)

    def reduce(op: str) -> None:
        right = operands.pop()
        left = operands.pop()
        operands.append(BinOp(op, left, right))

    while i < n:
        start = i
        c = token_string[i]
        i += 1
        if c.isspace():
            continue
        if after_operand:
            if c == ")":
                while operators and operators[-1] != "(":
                    reduce(operators.pop())
                if operators:
                    operators.pop()
                continue
            after_operand = False
            if c not in _PRECEDENCE:
                raise ValueError(f"Invalid operator symbol: {c!r}")
            while (operators and operators[-1] != "(" and
                   _PRECEDENCE[operators[-1]] >= _PRECEDENCE[c]):
                reduce(operators.pop())
            operators.append(c)
            continue
        if c == "(":
            operators.append("(")
            continue
        after_operand = True
        if c in "abcd":
            j = i
            while j < n and token_string[j] in "abcd":
                j += 1
            operands.append(Var(token_string[start:j]))
            i = j
            continue
        while i < n:
            ch = token_string[i]
            if not (ch.isdigit() or ch == "."):
                break
            i += 1
        tok = token_string[start:i]
        operands.append(Num(float(tok), tok))

    while operators:
        op = operators.pop()
        if op == "(":
            raise ValueError("Mismatched parentheses")
        reduce(op)
    expr = operands.pop()
    if operands:
        raise ValueError("Malformed expression")
    return expr


def _operand_token(gene: int, operand_values: Sequence[str]) -> str:
    idx = gene % len(OPERAND_SYMBOLS)
    if idx < 4:
        return operand_values[idx]
    return OPERAND_SYMBOLS[idx]


def _operator_token(gene: int) -> str:
    return OPERATOR_SYMBOLS[gene % len(OPERATOR_SYMBOLS)]


def build_token_string(genes: Sequence[int], operand_values: Sequence[str]) -> str:
    if len(genes) != GENE_COUNT:
        raise ValueError(f"Expected {GENE_COUNT} genes, got {len(genes)}")
    parts: List[str] = []
    for i, gene in enumerate(genes):
        if _IS_OPERAND[i]:
            parts.append(_operand_token(int(gene), operand_values))
        else:
            parts.append(_operator_token(int(gene)))
    return "".join(parts)


def evaluate_token_string(token_string: str) -> float:
    try:
        value = parse(token_string).evaluate()
    except (ValueError, ZeroDivisionError, OverflowError, ArithmeticError):
        return DEFAULT
    if value != value or value in (float("inf"), float("-inf")):
        return DEFAULT
    return float(value)


def predict(genes: Sequence[int], operand_str_values: Sequence[str]) -> float:
    return evaluate_token_string(build_token_string(genes, operand_str_values))


def evaluate_genes(genes: Sequence[int], operand_values: Sequence[float]) -> float:
    return predict(genes, [repr(float(v)) for v in operand_values])


_DISPLAY_OPS = {"+": "+", "-": "-", "*": "*", "/": "/",
                "m": "max", "n": "min", "p": "pow"}
_LATEX_OPS = {"+": "+", "-": "-", "*": r"\cdot", "/": "/"}


def _symbolic_core_string(genes: Sequence[int]) -> str:
    parts = []
    for i in range(13):
        g = int(genes[i])
        if _IS_OPERAND[i]:
            parts.append(OPERAND_SYMBOLS[g % len(OPERAND_SYMBOLS)])
        else:
            parts.append(OPERATOR_SYMBOLS[g % len(OPERATOR_SYMBOLS)])
    return "".join(parts)


def _render(node: Expr, fmt: str) -> str:
    if not isinstance(node, BinOp):
        return str(node)
    left = _render(node.left, fmt)
    right = _render(node.right, fmt)
    op = node.op
    if op in ("m", "n"):
        return f"{_DISPLAY_OPS[op]}({left}, {right})"
    if op == "p":
        if fmt == "latex":
            return f"{{{left}}}^{{{right}}}"
        if fmt == "python":
            return f"({left}) ** ({right})"
        return f"pow({left}, {right})"
    sym = _LATEX_OPS.get(op, op) if fmt == "latex" else op
    return f"({left} {sym} {right})"


@dataclass
class Formula:
    genes: List[int]

    @property
    def _ast(self) -> Expr:
        return parse(_symbolic_core_string(self.genes))

    def to_text(self) -> str:
        return _render(self._ast, "text")

    def to_latex(self) -> str:
        return _render(self._ast, "latex")

    def to_python(self) -> str:
        return _render(self._ast, "python")

    def to_java(self) -> str:
        return _render(self._ast, "text").replace("max(", "Math.max(") \
            .replace("min(", "Math.min(").replace("pow(", "Math.pow(")

    def size(self) -> int:
        return _count_nodes(self._ast)

    def depth(self) -> int:
        return _depth(self._ast)

    def operators_used(self) -> List[str]:
        ops: List[str] = []
        _collect_ops(self._ast, ops)
        return sorted(set(ops))

    def to_json(self) -> dict:
        return {
            "genes": list(self.genes),
            "text": self.to_text(),
            "latex": self.to_latex(),
            "python": self.to_python(),
            "java": self.to_java(),
            "size": self.size(),
            "depth": self.depth(),
            "operators_used": self.operators_used(),
            "note": ("Symbolic core of genes 0-12 (7 operands / 6 operators). "
                     "Genes 13-14 apply trailing-digit perturbation to the "
                     "final operand during numeric evaluation."),
        }

    def __str__(self) -> str:
        return self.to_text()


def _count_nodes(node: Expr) -> int:
    if not isinstance(node, BinOp):
        return 1
    return 1 + _count_nodes(node.left) + _count_nodes(node.right)


def _depth(node: Expr) -> int:
    if not isinstance(node, BinOp):
        return 1
    return 1 + max(_depth(node.left), _depth(node.right))


def _collect_ops(node: Expr, out: List[str]) -> None:
    if isinstance(node, BinOp):
        out.append(_DISPLAY_OPS[node.op])
        _collect_ops(node.left, out)
        _collect_ops(node.right, out)
