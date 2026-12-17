"""LangChain tools scoped to one collection of PDFs."""
import ast
import math
import operator
from pathlib import Path

from langchain_core.tools import tool

from retrieval import build_index, load_pdf, search

OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}


def arithmetic(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = arithmetic(node.operand)
        value = -operand if isinstance(node.op, ast.USub) else operand
    elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
        left, right = arithmetic(node.left), arithmetic(node.right)
        if isinstance(node.op, ast.Pow) and (type(right) is not int or abs(right) > 12):
            raise ValueError("Exponent out of range")
        value = OPS[type(node.op)](left, right)
    else:
        raise ValueError("Unsupported operation")
    if abs(value) > 10**100 or not math.isfinite(value):
        raise ValueError("Number out of range")
    return value


@tool
def calculator(expression: str) -> str:
    """Compute arithmetic using numbers, parentheses, +, -, *, /, //, %, or ** (integer powers -12 to 12)."""
    try:
        if len(expression) > 200:
            raise ValueError("Expression too long")
        tree = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 64:
            raise ValueError("Too many operations")
        return str(arithmetic(tree.body))
    except ZeroDivisionError:
        return "Error: division by zero."
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        return "Error: invalid or unsupported arithmetic."


def build_tools(paths):
    """Build a private index for this session and expose only the three tools."""
    files = [Path(path) for path in paths]
    names = [path.name for path in files]
    if len(set(name.casefold() for name in names)) != len(names):
        raise ValueError("Choose distinct PDF filenames for unambiguous citations.")
    index = build_index([chunk for path in files for chunk in load_pdf(path)])

    @tool
    def search_documents(query: str) -> str:
        """Search uploaded PDFs by keyword. Return up to three passages with file and page citations."""
        return search(index, query)

    @tool
    def list_documents() -> str:
        """List the filenames of PDFs loaded in this conversation."""
        return "\n".join(names) or "No PDFs loaded."

    return [search_documents, calculator, list_documents]
