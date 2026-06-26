"""Tests for the expression encoding, parser and evaluator."""

import math

import pytest

from tlsymreg import expression as ex
from tlsymreg.expression import Formula, build_token_string, evaluate_token_string, parse


def test_parse_basic_arithmetic():
    assert parse("1+1").evaluate() == 2
    assert parse("2*3").evaluate() == 6
    assert parse("1-0.5").evaluate() == 0.5


def test_operator_alphabet():
    # m = max, n = min, p = pow
    assert parse("0.2m0.8").evaluate() == 0.8
    assert parse("0.2n0.8").evaluate() == 0.2
    assert parse("0.5p2").evaluate() == pytest.approx(0.25)


def test_precedence_matches_reference_scheme():
    # In the reference engine ADD/SUB have the highest precedence value (4),
    # so they are reduced before MUL (3). "1+1*0" reduces (1+1) first -> 2*0 = 0.
    assert parse("1+1*0").evaluate() == 0


def test_default_on_malformed_number():
    # Two decimal points -> invalid numeric literal -> DEFAULT.
    assert evaluate_token_string("0.3330.666") == ex.DEFAULT


def test_default_on_division_by_zero():
    assert evaluate_token_string("1/0") == ex.DEFAULT


def test_build_token_string_layout():
    genes = list(range(15))  # 0..14
    vals = ["a", "b", "c", "d"]
    s = build_token_string(genes, vals)
    # gene 0 -> operand index 0 -> "a"; gene 1 -> operator index 1 -> "-"
    assert s.startswith("a-")
    # operands wrap mod 8, operators mod 7
    assert isinstance(s, str) and len(s) > 0


def test_evaluate_genes_returns_float():
    genes = [0, 0, 2, 0, 4, 0, 6, 0, 1, 0, 0, 0, 2, 4, 5]
    v = ex.evaluate_genes(genes, [0.8, 0.6, 0.4, 0.2])
    assert isinstance(v, float)
    assert math.isfinite(v)


def test_formula_export_formats():
    genes = [0, 0, 1, 0, 2, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0]  # a+b+c+d+a+a+a
    f = Formula(genes)
    assert "a" in f.to_text()
    assert isinstance(f.to_latex(), str)
    assert isinstance(f.to_python(), str)
    js = f.to_json()
    assert set(["genes", "text", "latex", "python", "size", "depth"]).issubset(js)
    assert f.size() >= 1 and f.depth() >= 1


def test_python_export_is_evaluable():
    genes = [0, 0, 1, 2, 2, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0]
    f = Formula(genes)
    a, b, c, d = 0.8, 0.6, 0.4, 0.2  # noqa: F841 (used by eval)
    val = eval(f.to_python(), {"max": max, "min": min}, {"a": a, "b": b, "c": c, "d": d})
    assert isinstance(val, float)
