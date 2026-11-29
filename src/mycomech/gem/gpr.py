"""Evaluate gene-protein-reaction rules on protein abundance ratios.

AND (complex) -> min, OR (isozymes) -> mean of ratios. Genes without data
count as ratio 1. Pure Python so it is testable without cobra.
"""
import re

_TOKEN = re.compile(r"\(|\)|\band\b|\bor\b|[^\s()]+", re.IGNORECASE)


def parse(rule):
    tokens = _TOKEN.findall(rule or "")
    if not tokens:
        return None
    pos = 0

    def expr():
        nonlocal pos
        node = term()
        items = [node]
        while pos < len(tokens) and tokens[pos].lower() == "or":
            pos += 1
            items.append(term())
        return ("or", items) if len(items) > 1 else node

    def term():
        nonlocal pos
        node = atom()
        items = [node]
        while pos < len(tokens) and tokens[pos].lower() == "and":
            pos += 1
            items.append(atom())
        return ("and", items) if len(items) > 1 else node

    def atom():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok == "(":
            node = expr()
            pos += 1  # ')'
            return node
        return ("gene", tok)

    return expr()


def evaluate(tree, ratio):
    """ratio: dict gene -> abundance ratio vs reference."""
    if tree is None:
        return 1.0
    kind, val = tree
    if kind == "gene":
        return ratio.get(val, 1.0)
    vals = [evaluate(t, ratio) for t in val]
    return min(vals) if kind == "and" else sum(vals) / len(vals)


def genes(tree):
    if tree is None:
        return set()
    kind, val = tree
    if kind == "gene":
        return {val}
    return set().union(*(genes(t) for t in val))
