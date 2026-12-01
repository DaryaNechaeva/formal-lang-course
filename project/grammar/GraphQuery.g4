grammar GraphQuery;

prog
    : stmt* EOF_MARKER? EOF
    ;

stmt
    : bind
    | add
    | remove
    | declare
    ;

declare
    : LET VAR IS GRAPH
    ;

bind
    : LET VAR ASSIGN expr
    ;

remove
    : REMOVE (VERTEX | EDGE | VERTICES) expr FROM VAR
    ;

add
    : ADD (VERTEX | EDGE) expr TO VAR
    ;

expr
    : NUM
    | CHAR
    | VAR
    | edge_expr
    | set_expr
    | regexp
    | select
    ;

set_expr
    : LBRACK expr (COMMA expr)* RBRACK
    ;

edge_expr
    : LPAREN expr COMMA expr COMMA expr RPAREN
    ;

regexp
    : CHAR
    | VAR
    | LPAREN regexp RPAREN
    | regexp CARET range
    | regexp DOT regexp
    | regexp AMP regexp
    | regexp PIPE regexp
    ;

range
    : LBRACK NUM RANGE_DOTS NUM? RBRACK
    ;

select
    : v_filter? v_filter? RETURN VAR (COMMA VAR)? WHERE VAR REACHABLE FROM VAR IN VAR BY expr
    ;

v_filter
    : FOR VAR IN expr
    ;

LET       : 'let' ;
IS        : 'is' ;
GRAPH     : 'graph' ;
REMOVE    : 'remove' ;
VERTEX    : 'vertex' ;
EDGE      : 'edge' ;
VERTICES  : 'vertices' ;
FROM      : 'from' ;
ADD       : 'add' ;
TO        : 'to' ;
RETURN    : 'return' ;
WHERE     : 'where' ;
REACHABLE : 'reachable' ;
IN        : 'in' ;
BY        : 'by' ;
FOR       : 'for' ;

ASSIGN     : '=' ;
COMMA      : ',' ;
LPAREN     : '(' ;
RPAREN     : ')' ;
LBRACK     : '[' ;
RBRACK     : ']' ;
RANGE_DOTS : '..' ;
DOT        : '.' ;
CARET      : '^' ;
AMP        : '&' ;
PIPE       : '|' ;

VAR  : [a-z][a-z0-9]* ;
NUM  : '0' | [1-9][0-9]* ;
CHAR : '"' [a-z] '"' ;

WS : [ \t\r\n]+ -> skip ;
EOF_MARKER : '<EOF>';
