import unittest

from .bench import cases, db_for, equal, execute, grade


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dbs = [db_for(i) for i in (0, 1)]
        cls.q = {q["id"]: q for q in cases()}

    @classmethod
    def tearDownClass(cls):
        for db in cls.dbs:
            db.close()

    def test_all(self):
        self.assertEqual(len(self.q), 16)
        for q in self.q.values():
            self.assertTrue(grade(self.dbs, q, q["sql"])["correct"])
            for db in self.dbs:
                self.assertTrue(execute(db, q["sql"])[1])

    def test_alternate(self):
        self.assertTrue(
            grade(
                self.dbs,
                self.q["Q01"],
                "SELECT d.description AS diagnosis FROM dtc_codes d WHERE 'P0301'=d.code",
            )["correct"]
        )

    def test_false_pass(self):
        q = self.q["Q15"]
        for sql in [
            q["sql"].replace("sum(l.qty)", "count(l.part_number)"),
            q["sql"].replace("LEFT JOIN", "JOIN"),
        ]:
            self.assertEqual(
                grade(self.dbs, q, sql),
                {"original": "pass", "variant": "wrong result", "correct": False},
            )

    def test_duplicate_rows(self):
        self.assertFalse(equal((1, [(1,), (1,)]), (1, [(1,)]), False))
        self.assertTrue(equal((1, [(1,), (None,)]), (1, [(None,), (1,)]), False))
        self.assertFalse(equal((1, [(1,), (None,)]), (1, [(None,), (1,)]), True))

    def test_restrictions(self):
        for sql in [
            "DELETE FROM vehicles",
            'ATTACH DATABASE "something" AS aux',
            "SELECT 1; SELECT 2",
            "SELECT * FROM sqlite_schema",
            'SELECT load_extension("x")',
            "WITH a AS (SELECT 1) DELETE FROM vehicles",
        ]:
            self.assertTrue(
                grade(self.dbs, self.q["Q01"], sql)["original"].startswith("error:")
            )

    def test_mutations(self):
        for key, old, new in [
            ("Q12", " GROUP BY p.name", ""),
            ("Q12", " AND r.vin<>v.vin", ""),
            ("Q13", "distinct wo_id", "*"),
            ("Q16", ">=2", "=2"),
        ]:
            q = self.q[key]
            with self.subTest(key=key):
                self.assertEqual(
                    grade(self.dbs, q, q["sql"].replace(old, new))["variant"],
                    "wrong result",
                )
