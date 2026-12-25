import math
import unittest

from ywm_research.structure import (
    Capability, Expr, GenerationEvidence, GeneratorPolicy, ModuleRecord, ModuleStore,
    ProgramWitness, ValidationExample, canonical, compress, mine_abstractions,
)


def v(name):
    return Expr.var(name)


def op(name, *args):
    return Expr.call(name, *args)


def examples(program, names, start, library=None):
    return tuple(
        ValidationExample.from_row(
            row := dict(zip(names, (start + i, start + 2 * i + 1))),
            program.evaluate(row, library),
        )
        for i in range(3)
    )


def form(a, b):
    return op("add", op("mul", op("add", a, b), op("sub", a, b)),
              op("abs", op("add", a, b)))


class ExpressionTests(unittest.TestCase):
    def test_scalar_json_and_content_identity(self):
        expression = op("add", v("x"), Expr.const(2))
        self.assertEqual(expression.evaluate({"x": 3}), 5.0)
        self.assertEqual(Expr.from_json(expression.to_json()), expression)
        self.assertEqual(expression.digest(), op("add", Expr.const(2), v("x")).digest())
        self.assertEqual(Expr.const(-0.0).digest(), Expr.const(0.0).digest())
        self.assertNotEqual(canonical(op("sub", v("x"), v("y"))),
                            canonical(op("sub", v("y"), v("x"))))
        self.assertEqual(expression.size(), 3)
        self.assertEqual(expression.cost(), 3)

    def test_unknown_operations_invalid_arguments_and_nonfinite_rejected(self):
        for bad in (
            {"op": "unknown", "args": [{"var": "x"}]},
            {"op": "add", "args": [{"var": "x"}]},
            {"const": True},
            {"const": 2**53 + 1},
            {"var": " x"},
            {"const": float("nan")},
            {"var": "x", "extra": 0},
            {"op": "neg", "args": "x"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Expr.from_json(bad)
        with self.assertRaises(ValueError):
            v("x").evaluate({"x": math.inf})
        with self.assertRaises(ValueError):
            op("div", v("x"), Expr.const(0)).evaluate({"x": 1})
        with self.assertRaises(ValueError):
            v("x").validate(allowed_vars={"y"})

    def test_module_has_callable_interface_and_expanded_cost(self):
        inner = Capability(("a","b"), op("add", v("a"), v("b")))
        outer = Capability(("a",), Expr.ref(inner.id, v("a"), Expr.const(2)))
        library = {inner.id: inner, outer.id: outer}
        root = Expr.ref(outer.id, v("x"))
        self.assertEqual(root.evaluate({"x": 3}, library), 5.0)
        self.assertEqual(root.size(), 2)
        self.assertGreater(root.size(library, expanded=True), root.size())
        self.assertGreater(root.cost(library), root.size())
        self.assertEqual(Capability.from_json(outer.to_json()), outer)
        with self.assertRaises(ValueError):
            Expr.ref(outer.id).evaluate({}, library)
        with self.assertRaises(ValueError):
            root.evaluate({"x": 3}, {})
        with self.assertRaises(ValueError):
            Capability(("a",), v("b"))

    def test_recursion_and_corrupt_library_rejected(self):
        cap = Capability(("x",), Expr.ref("other", v("x")))
        with self.assertRaises(ValueError):
            Expr.ref(cap.id, Expr.const(1)).validate(library={cap.id: cap, "other": cap})


class StructureTests(unittest.TestCase):
    def witnesses(self):
        a, b = v("x"), v("y")
        c, d = v("u"), v("v")
        first = form(a, b)
        second = form(c, d)
        expr_a = op("add", first, op("abs", first))
        expr_b = op("sub", second, op("neg", second))
        return (
            ProgramWitness("p1", "table_balance", expr_a, examples(expr_a, ("x","y"), 10)),
            ProgramWitness("p2", "table_change", expr_b, examples(expr_b, ("u","v"), 100)),
        )

    def test_abstraction_needs_independent_verified_sources(self):
        first, second = self.witnesses()
        found = mine_abstractions((first, second))
        self.assertTrue(found)
        candidate = max(found, key=lambda a: a.capability.expr.size())
        self.assertEqual(set(candidate.sources), {"p1","p2"})
        self.assertEqual(set(candidate.families), {"table_balance","table_change"})
        self.assertEqual(candidate.capability.params, ("p0","p1"))
        self.assertFalse(mine_abstractions((first,)))
        repeated_family = ProgramWitness("p3", first.family, second.expr, second.examples)
        self.assertFalse(mine_abstractions((first, repeated_family)))
        bad = ProgramWitness("p3", second.family, second.expr, (
            ValidationExample.from_row({"u": 1, "v": 2}, 999),
            ValidationExample.from_row({"u": 3, "v": 4}, 999),
        ))
        with self.assertRaises(ValueError):
            mine_abstractions((first, bad))

    def test_duplicate_validation_rows_do_not_imply_independent_evidence(self):
        first, second = self.witnesses()
        overlap = ProgramWitness(
            "p3", second.family, second.expr,
            examples(second.expr, ("u","v"), 10),
        )
        with self.assertRaises(ValueError):
            mine_abstractions((first, overlap))

    def test_unused_columns_cannot_manufacture_independent_rows(self):
        first, second = self.witnesses()
        copied = []
        for case in examples(second.expr, ("u","v"), 10):
            row = dict(case.row)
            row["unused"] = 5000 + row["u"]
            copied.append(ValidationExample.from_row(row, case.target))
        fake = ProgramWitness("p3", second.family, second.expr, tuple(copied))
        with self.assertRaises(ValueError):
            mine_abstractions((first, fake))

    def test_abstraction_actually_compresses_and_preserves_outputs(self):
        witnesses = self.witnesses()
        candidate = max(mine_abstractions(witnesses), key=lambda a:a.capability.expr.size())
        report = compress(witnesses, candidate)
        self.assertTrue(report.accepted)
        self.assertLess(report.after_representation, report.before_representation)
        self.assertGreater(report.before_execution, 0)
        self.assertGreater(report.after_execution, 0)
        self.assertIn(candidate.capability.id, report.library)
        for source, rewritten in zip(witnesses, report.expressions):
            for case in source.examples:
                self.assertAlmostEqual(rewritten.evaluate(case.row, report.library), case.target)

    def test_abstraction_repetition_not_confused_with_distinct_bindings(self):
        a = op("add", v("x"), v("x"))
        b = op("add", v("u"), v("v"))
        first = ProgramWitness("p1", "one", a, (
            ValidationExample.from_row({"x": 1}, 2),
            ValidationExample.from_row({"x": 2}, 4),
        ))
        second = ProgramWitness("p2", "two", b, examples(b, ("u","v"), 100))
        self.assertFalse(mine_abstractions((first, second)))

    def test_raw_store_cannot_contain_missing_dependency(self):
        first, _ = self.witnesses()
        cap = Capability(("x",), Expr.ref("missing", v("x")))
        record = ModuleRecord(cap, (first,))
        with self.assertRaises(ValueError):
            ModuleStore((record,))

    def test_retirement_and_pruning_preserve_dependencies(self):
        first, second = self.witnesses()
        abstraction = max(mine_abstractions((first,second)), key=lambda a:a.capability.expr.size())
        store = ModuleStore().publish_abstraction(abstraction)
        cap = abstraction.capability
        foo = Capability(("x","y"), op("neg", Expr.ref(cap.id, v("x"), v("y"))))
        witness = ProgramWitness("variant", "table_inverse", foo.expr,
                                 examples(foo.expr, ("x","y"), 200, store.library))
        store2 = store.differentiate(cap.id, foo, witness)
        self.assertIn(cap.id, store2.library)
        self.assertIn(foo.id, store2.library)
        with self.assertRaises(ValueError):
            store2.retire(cap.id)
        with self.assertRaises(ValueError):
            store2.retire(foo.id, roots=(Expr.ref(foo.id, Expr.const(1), Expr.const(2)),))
        pruned = store2.retire(foo.id).prune()
        self.assertNotIn(foo.id, pruned.library)
        self.assertIn(cap.id, pruned.library)
        self.assertIn(foo.id, store2.library)


class GeneratorTests(unittest.TestCase):
    def test_immutable_adaptation_and_compositional_prior(self):
        fixed = GeneratorPolicy.fixed()
        rows = (
            GenerationEvidence("mul", 10, 9, ("mul", "add"), 100),
            GenerationEvidence("add", 10, 1, (), 100),
            GenerationEvidence("mul", 10, 8, ("mul", "add"), 80),
        )
        learned = fixed.adapted(rows)
        self.assertNotEqual(learned.ordered_ops(2), fixed.ordered_ops(2))
        self.assertEqual(learned.ordered_ops(2)[0], "mul")
        self.assertEqual(learned.ordered_patterns()[0].pattern, ("mul","add"))
        self.assertEqual(learned.history, rows)
        self.assertEqual(fixed.history, ())
        self.assertEqual(GeneratorPolicy.from_json(learned.to_json()), learned)
        self.assertEqual(GeneratorPolicy.from_json(fixed.to_json()), fixed)
        self.assertEqual(set(fixed.ordered_ops()), set(learned.ordered_ops()))

    def test_invalid_evidence_cannot_mutate_policy(self):
        fixed = GeneratorPolicy.fixed()
        for record in (
            ("add", 1, 2, (), 1),
            ("unknown", 2, 1, (), 1),
            ("add", 1, 1, ("unknown",), 1),
            ("add", 1, 1, (), -2),
        ):
            with self.assertRaises(ValueError):
                fixed.adapted((GenerationEvidence(*record),))
        self.assertEqual(fixed.history, ())


if __name__ == "__main__":
    unittest.main()
