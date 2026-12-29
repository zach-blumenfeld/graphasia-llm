"""SQLite execution accuracy on the AutoFix workshop. No cloud services."""

import csv
import hashlib
import json
import re
import sqlite3
import sys
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = HERE / "local"
REV = "c738fac77564e248f94e467a002d426a38fd363f"
URL = (
    "https://raw.githubusercontent.com/zach-blumenfeld/genai-workshop-lakehouse/"
    + REV
    + "/sources/warehouse/"
)
DDL = """
CREATE TABLE vehicles(vin TEXT PRIMARY KEY, make TEXT, model TEXT, year INTEGER, engine TEXT);
CREATE TABLE dtc_codes(code TEXT PRIMARY KEY, description TEXT);
CREATE TABLE procedures(procedure_id TEXT PRIMARY KEY, name TEXT, labor_hours REAL);
CREATE TABLE parts(part_number TEXT PRIMARY KEY, name TEXT, superseded_by TEXT);
CREATE TABLE work_orders(wo_id TEXT PRIMARY KEY, vin TEXT REFERENCES vehicles(vin), opened TEXT, odometer INTEGER, complaint TEXT, dtc_code TEXT REFERENCES dtc_codes(code), procedure_id TEXT REFERENCES procedures(procedure_id), comeback INTEGER CHECK(comeback IN (0,1)));
CREATE TABLE work_order_parts(wo_id TEXT REFERENCES work_orders(wo_id), part_number TEXT REFERENCES parts(part_number), qty INTEGER, PRIMARY KEY(wo_id,part_number));
"""
TABLES = re.findall("CREATE TABLE (\\w+)", DDL)
MEANINGS = {
    "vehicles": "One row per vehicle. Year is model year.",
    "dtc_codes": "One row per diagnostic trouble code.",
    "procedures": "One row per service procedure. Labor hours are standard hours per visit.",
    "parts": "One row per catalog part. A nonnull superseded_by points from an old part to its replacement.",
    "work_orders": "One row per repair visit. Dates use YYYY-MM-DD. Comeback 1 means the vehicle returned for the same problem. Comeback rate is the fraction of visits flagged 1.",
    "work_order_parts": "One line per visit and installed part. Units installed means the sum of qty, not the line count. Joining to visits can multiply visits.",
}


def connect(p):
    return sqlite3.connect(p.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def prepare(source=None):
    HOME.mkdir(exist_ok=True)
    hashes = {
        f: h
        for h, f in (
            s.split() for s in (HERE / "sources.sha256").read_text().splitlines()
        )
    }
    tmp = HOME / "building.tmp"
    if tmp.exists():
        tmp.unlink()
    db = sqlite3.connect(tmp)
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(DDL)
    for t in TABLES:
        name = t + ".csv"
        raw = (
            (Path(source) / name).read_bytes()
            if source
            else urllib.request.urlopen(URL + name, timeout=60).read()
        )
        if hashlib.sha256(raw).hexdigest() != hashes[name]:
            raise ValueError(name + " digest mismatch")
        rows = csv.reader(raw.decode("utf-8-sig").splitlines())
        cols = next(rows)
        assert cols == [x[1] for x in db.execute("pragma table_info(" + t + ")")]

        def convert(row, t=t):
            if t == "work_orders":
                row[-1] = {"true": 1, "false": 0}[row[-1]]
            return [None if x == "" else x for x in row]

        db.executemany(
            f"INSERT INTO {t} VALUES ({','.join('?' for c in cols)})",
            map(convert, rows),
        )
        print(t, db.execute("select count(*) from " + t).fetchone()[0])
    assert not db.execute("pragma foreign_key_check").fetchall()
    db.commit()
    g = metadata(db)
    (HOME / "graph.json").write_text(json.dumps(g, indent=2))
    db.close()
    tmp.replace(HOME / "autofix.sqlite")


def metadata(db):
    nodes = []
    edges = []
    names = {}
    links = []
    schema = []

    def node(name, typ, description):
        names[name] = len(nodes)
        nodes.append(
            {"name": name, "type": typ, "description": description, "neighbors": []}
        )

    node("autofix", "database", "AutoFix service warehouse")
    node("service", "schema", "SQLite tables are unqualified")
    edges.append([0, 1, 0])
    for t in TABLES:
        node(t, "table", MEANINGS[t])
        edges.append([1, names[t], 0])
        cols = []
        for _, c, typ, _, _, pk in db.execute("pragma table_info(" + t + ")"):
            key = t + "." + c
            node(key, "column", typ + (" primary key component" if pk else ""))
            cols.append(c + " " + typ + (" PK" if pk else ""))
            edges.append([names[t], names[key], 0])
        schema.append(t + "(" + ", ".join(cols) + ")")
        for _, _, target, c, other, *_ in db.execute(
            "pragma foreign_key_list(" + t + ")"
        ):
            links.append((t + "." + c, target + "." + other))
    links.append(("parts.superseded_by", "parts.part_number"))
    for a, b in links:
        edges.append([names[a], names[b], 1])
    edges += [[b, a, k + 2] for a, b, k in edges]
    for a, b, k in edges:
        nodes[a]["neighbors"].append([k, b])
    return {
        "nodes": nodes,
        "edges": edges,
        "relations": ["contains", "references", "belongs to", "referenced by"],
        "schema": "\n".join(schema),
        "context": "\n".join(a + " references " + b for a, b in links)
        + "\n"
        + "\n".join(t + ": " + v for t, v in MEANINGS.items()),
    }


def db_for(variant):
    db = connect(HOME / "autofix.sqlite")
    if variant:
        copy = sqlite3.connect(":memory:")
        db.backup(copy)
        db.close()
        db = copy
        db.executescript("""UPDATE work_order_parts SET qty=1+rowid%4;
    UPDATE work_orders SET comeback=1-comeback WHERE rowid%5=0;
    UPDATE procedures SET labor_hours=round(labor_hours+0.1*(rowid%4),1);
    INSERT INTO vehicles VALUES('TEST-ZERO','Test','Falcon',2022,'2.0T');
    INSERT INTO work_orders VALUES('TEST-NOPART','TEST-ZERO','2025-01-11',12000,'test','P0301','PROC-SPARK-PLUG',1);
    INSERT INTO vehicles VALUES('TEST-NOVISIT','Test','Falcon',2022,'2.0T');
    UPDATE work_orders SET vin='FAL20T20220002' WHERE wo_id=(SELECT min(wo_id) FROM work_orders WHERE dtc_code='P0301' AND opened<'2025');
    INSERT INTO work_orders VALUES('TEST-MULTI','FAL20T20220002','2023-01-11',12000,'test','P0300','PROC-IGN-COIL',1);
    INSERT INTO work_order_parts VALUES('TEST-MULTI','IC-2042-A',1),('TEST-MULTI','TB-3320',2),('TEST-MULTI','SP-1108',3);
    """)
        assert not db.execute("pragma foreign_key_check").fetchall()
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 200000)
    db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 12000)

    def authorize(op, a, b, *_):
        if op == sqlite3.SQLITE_READ and a in TABLES:
            return sqlite3.SQLITE_OK
        if op in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if op == sqlite3.SQLITE_FUNCTION and b.lower() in [
            "abs",
            "avg",
            "cast",
            "coalesce",
            "count",
            "date",
            "dense_rank",
            "floor",
            "glob",
            "ifnull",
            "instr",
            "julianday",
            "lag",
            "length",
            "like",
            "lower",
            "ltrim",
            "max",
            "min",
            "nullif",
            "rank",
            "replace",
            "round",
            "row_number",
            "rtrim",
            "strftime",
            "substr",
            "substring",
            "sum",
            "total",
            "trim",
            "upper",
        ]:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    db.set_authorizer(authorize)
    return db


def execute(db, sql):
    if not re.match(r"(?is)^\s*(select|with)\b", sql):
        raise ValueError("Expected SELECT or WITH")
    ticks = iter(range(30000))
    db.set_progress_handler(lambda: next(ticks, None) is None, 1000)
    cur = db.execute(sql)
    rows = cur.fetchmany(5001)
    if len(rows) > 5000 or sum(len(str(r)) for r in rows) > 1000000:
        raise ValueError("result too large")
    return len(cur.description), rows


def equal(ref, got, ordered):
    if ref[0] != got[0] or len(ref[1]) != len(got[1]):
        return False

    def norm(row):
        return tuple(round(v, 6) if isinstance(v, float) else v for v in row)

    a, b = ([norm(r) for r in rows] for _, rows in (ref, got))
    return a == b if ordered else Counter(a) == Counter(b)


def grade(dbs, case, sql):
    out = {}
    for i, db in enumerate(dbs):
        gold = execute(db, case["sql"])
        try:
            got = execute(db, sql)
            status = "pass" if equal(gold, got, case["ordered"]) else "wrong result"
        except (sqlite3.Error, ValueError, OverflowError) as e:
            status = "error: " + str(e)
        out[["original", "variant"][i]] = status
    out["correct"] = all(v == "pass" for v in out.values())
    return out


def cases():
    return json.loads((HERE / "evaluation.json").read_text())


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(*sys.argv[2:])
    elif sys.argv[1] == "grade":
        answers = json.loads(Path(sys.argv[2]).read_text())
        dbs = [db_for(i) for i in (0, 1)]
        results = {q["id"]: grade(dbs, q, answers.get(q["id"], "")) for q in cases()}
        print(json.dumps(results, indent=2))
        print(sum(r["correct"] for r in results.values()), "/", len(results))
