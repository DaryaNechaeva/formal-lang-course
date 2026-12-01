from antlr4 import (
    CommonTokenStream,
    InputStream,
    ParseTreeWalker,
    ParserRuleContext,
    Token,
)
from antlr4.error.ErrorListener import ErrorListener
from antlr4.tree.Tree import ParseTreeListener, TerminalNode

from project.generated.grammar.GraphQueryLexer import GraphQueryLexer
from project.generated.grammar.GraphQueryParser import GraphQueryParser


class _ErrorCollector(ErrorListener):
    def __init__(self) -> None:
        super().__init__()
        self.errors: list[tuple] = []

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e) -> None:
        self.errors.append((line, column, msg))


def program_to_tree(program: str) -> tuple[ParserRuleContext, bool]:
    collector = _ErrorCollector()
    lexer = GraphQueryLexer(InputStream(program))
    parser = GraphQueryParser(CommonTokenStream(lexer))
    for recognizer in (lexer, parser):
        recognizer.removeErrorListeners()
        recognizer.addErrorListener(collector)

    tree = parser.prog()
    return tree, not collector.errors


class _NodeCounter(ParseTreeListener):
    def __init__(self) -> None:
        self.count = 0

    def enterEveryRule(self, ctx: ParserRuleContext) -> None:
        self.count += 1

    def visitTerminal(self, node: TerminalNode) -> None:
        self.count += 1

    def visitErrorNode(self, node) -> None:
        self.count += 1


def nodes_count(tree: ParserRuleContext) -> int:
    counter = _NodeCounter()
    ParseTreeWalker.DEFAULT.walk(counter, tree)
    return counter.count


class _ProgramTextBuilder(ParseTreeListener):
    def __init__(self) -> None:
        self._lexemes: list[str] = []

    def visitTerminal(self, node: TerminalNode) -> None:
        if node.symbol.type != Token.EOF:
            self._lexemes.append(node.getText())

    def build(self) -> str:
        return " ".join(self._lexemes)


def tree_to_program(tree: ParserRuleContext) -> str:
    builder = _ProgramTextBuilder()
    ParseTreeWalker.DEFAULT.walk(builder, tree)
    return builder.build()
