"""Conservative normal forms for finite typed expressions on a fixed input domain."""

from ywm_program import Expr


def normal(tree, zero=(), positive=()):
    """Domain facts are local to one search. Never publish a simplified candidate."""
    cache = {}

    def visit(x):
        if x in cache:
            return cache[x]
        op = x.op
        args = tuple(visit(a) for a in x.args)
        if not args:
            y = None if op in zero else x
        elif op == "select":
            test, left, right = args
            if test is None or left == right:
                y = right
            elif not test.args and test.op in positive:
                y = left
            else:
                y = Expr(op, tuple(z if z is not None else null for z in args))
        elif op == "softsign":
            y = None if args[0] is None else Expr(op, args)
        elif op == "neg":
            a = args[0]
            y = None if a is None else a.args[0] if a.op == "neg" else Expr(op, args)
        else:
            a, b = args
            if (
                op in ("product", "scale", "divide")
                and a is None
                or op == "product"
                and b is None
            ):
                y = None
            elif op == "sub" and a == b:
                y = None
            elif op == "mean" and a == b:
                y = a
            elif op in ("add", "sub") and b is None:
                y = a
            elif op == "add" and a is None:
                y = b
            elif op == "sub" and a is None:
                y = Expr("neg", (b,))
            else:
                pair = tuple(z if z is not None else null for z in args)
                if op in ("mean", "product", "add"):
                    pair = tuple(sorted(pair, key=lambda a: a.describe()))
                y = Expr(op, pair)
        cache[x] = y
        return y

    null = Expr("sub", (Expr("position"),) * 2)
    return visit(tree)
