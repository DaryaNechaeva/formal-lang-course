import pytest
from antlr4 import ParserRuleContext

from project.query_parser import nodes_count, program_to_tree, tree_to_program

VALID_QUERIES = [
    "",
    " \t\n",
    "let g is graph",
    "let x = 0",
    "let y = 67",
    "let z = x",
    "let arr = [1, 4, 2]",
    'let tup = (1, "a", 2)',
    "add vertex 52 to g",
    'add edge (1, "a", 2) to g',
    "remove vertex 1 from g",
    "remove vertices [1, 2] from g",
    'remove edge (1, "a", 2) from g',
    'let q = ("a" | "b") . "c" & "d"',
    'let q = "a"^[0..]',
    'let q = "a"^[1..3]',
    "let res = return u where u reachable from v in g by q",
    "let res = for v in [1] return u where u reachable from v in g by q",
    "let res = for v in [1] for u in [2, 3] return u, v where u reachable from v in g by q",
    """
    let g is graph
    add edge (1, "a", 2) to g
    let q = ("a" | "b")^[1..3] . "c"
    let res = for v in [1, 2] return u, v
      where u reachable from v in g by q
    remove vertices [2] from g
    """,
    """
    let g is graph

    add edge (1, "a", 2) to g
    add edge (2, "a", 3) to g
    add edge (3, "a", 1) to g
    add edge (1, "c", 5) to g
    add edge (5, "b", 4) to g
    add edge (4, "b", 5) to g

    let q = "a"^[1..3] . q . "b"^[2..3] | "c"

    let r1 = for v in [2] return u where u reachable from v in g by q

    add edge (5, "d", 6) to g

    let r2 = for v in [2,3] return u,v where u reachable from v in g by (q . "d")
    """,
]

SYNTAX_INVALID_QUERIES = [
    "let x 1",
    "let g is",
    "let x =",
    "let x = [1 2]",
    "let x = []",
    'add edge (1, "a") to g',
    "add vertex 1 from g",
    "remove vertex 1 to g",
    'let q = "a"^[..3]',
    'let q = "a" |',
    "let res = return u where u reachable from v in g",
    "let g is graph extra",
]

LEXER_INVALID_QUERIES = [
    "let g is graph @",
    "@",
    'let s = "unterminated',
    "LET g is graph",
    "let x = -1",
]


@pytest.mark.parametrize("program", VALID_QUERIES)
def test_program_to_tree_valid(program: str) -> None:
    """Check that valid GraphQuery programs parse without syntax or lexer errors."""
    tree, is_valid = program_to_tree(program)

    assert is_valid is True
    assert isinstance(tree, ParserRuleContext)
    assert nodes_count(tree) > 0


@pytest.mark.parametrize("program", SYNTAX_INVALID_QUERIES)
def test_program_to_tree_syntax_errors(program: str) -> None:
    """Check that syntactically invalid programs are rejected."""
    _, is_valid = program_to_tree(program)
    assert is_valid is False


@pytest.mark.parametrize("program", LEXER_INVALID_QUERIES)
def test_program_to_tree_lexer_errors(program: str) -> None:
    """Check that invalid tokens or unclosed literals are rejected."""
    _, is_valid = program_to_tree(program)
    assert is_valid is False


@pytest.mark.parametrize(
    ("program", "expected_nodes"),
    [
        ("", 2),
        ("let g is graph", 8),
        ("let x = 1", 9),
    ],
)
def test_nodes_count_exact_values(program: str, expected_nodes: int) -> None:
    """Check exact node count including rules, terminals, and EOF."""
    tree, is_valid = program_to_tree(program)

    assert is_valid is True
    assert nodes_count(tree) == expected_nodes


def test_nodes_count_ignores_whitespace_differences() -> None:
    """Check that layout whitespace does not change the parse tree node count."""
    compact_tree, compact_valid = program_to_tree("let x=1")
    spaced_tree, spaced_valid = program_to_tree("\n  let\t x = 1 \n")

    assert compact_valid is True
    assert spaced_valid is True
    assert nodes_count(compact_tree) == nodes_count(spaced_tree)


def test_tree_to_program_single_statement() -> None:
    """Check formatting of a simple parsed statement."""
    tree, is_valid = program_to_tree("let x = 1")

    assert is_valid is True
    assert tree_to_program(tree) == "let x = 1"


@pytest.mark.parametrize("program", VALID_QUERIES)
def test_tree_to_program_round_trip(program: str) -> None:
    """Check that reconstructing and re-parsing preserves tree structure and node count."""
    tree, is_valid = program_to_tree(program)
    assert is_valid is True

    reconstructed = tree_to_program(tree)
    assert "<EOF>" not in reconstructed

    reparsed_tree, reparsed_valid = program_to_tree(reconstructed)
    assert reparsed_valid is True
    assert reparsed_tree.toStringTree(recog=None) == tree.toStringTree(recog=None)
    assert nodes_count(reparsed_tree) == nodes_count(tree)
    assert tree_to_program(reparsed_tree) == reconstructed
