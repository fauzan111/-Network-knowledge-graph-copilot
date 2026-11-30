import time

import pytest
from neo4j.exceptions import ClientError, Neo4jError

from netkg.graph import get_driver, neo4j_available
from netkg.readonly import check_read_only, run_read_only, strip_literals

WRITES = [
    "MATCH (n) SET n.x = 1 RETURN n",
    "match (n) detach delete n return 1",
    "CREATE (n:X) RETURN n",
    "MERGE (n:X {a: 1}) RETURN n",
    "MATCH (n) CALL { WITH n CREATE (:Y) } RETURN n",
    "CALL apoc.create.node(['X'], {}) YIELD node RETURN node",
    "RETURN apoc.create.uuid() AS u",
    "MATCH (n) RETURN n; MATCH (m) DELETE m",
    "LOAD CSV FROM 'file:///x' AS r RETURN r",
    "MATCH (n) FOREACH (x IN [1] | SET n.a = x) RETURN n",
    "CALL db.labels() YIELD label RETURN label",
    # reviewer's bypasses: a comment opener inside a string used to hide the write clause
    "MATCH (n:Router) WHERE n.name = '//' SET n.x = 1\nRETURN n",
    "MATCH (n) WHERE n.name='a//b' DETACH DELETE n\nRETURN 1",
    "MATCH (n) WHERE n.name = '/*' DELETE n RETURN 1 // */",
    "MATCH (n) WHERE n.name = \"it\\\"s //\" SET n.x = 1 RETURN n",
]

READS = [
    "MATCH (r:Router) RETURN r.name AS name ORDER BY name",
    "MATCH (n) WHERE n.u = 'http://x' RETURN n",
    "MATCH (n) WHERE n.name = 'DELETE me; SET x' RETURN n.set AS s, n.created AS c",
    "MATCH (n) // a comment with CREATE\nRETURN n",
    "MATCH (n) /* SET */ RETURN `n`.`set`",
    "MATCH (n) CALL { WITH n MATCH (n)--(m) RETURN count(m) AS d } RETURN n, d;",
]


@pytest.mark.parametrize("q", WRITES)
def test_writes_refused(q):
    assert check_read_only(q) is not None, q


@pytest.mark.parametrize("q", READS)
def test_reads_allowed(q):
    assert check_read_only(q) is None, (q, check_read_only(q))


def test_strip_literals_is_single_pass():
    assert strip_literals("a '//' SET b") == "a '' SET b"
    assert strip_literals("a /* 'x */ b") == "a   b"
    assert strip_literals("x // y\nz") == "x  \nz"


needs_neo4j = pytest.mark.skipif(not neo4j_available(), reason="Neo4j not running")


@pytest.mark.neo4j
@needs_neo4j
def test_server_refuses_writes_in_read_transaction():
    """Second barrier: even if the guard were bypassed, a read transaction cannot write."""
    from neo4j import READ_ACCESS

    with get_driver() as d, d.session(default_access_mode=READ_ACCESS) as s:
        with pytest.raises(Neo4jError):
            s.execute_read(lambda tx: tx.run("CREATE (:GuardProbe) RETURN 1").consume())
        d.execute_query("MATCH (n:GuardProbe) DELETE n")  # clean up if the server ever allowed it
        assert d.execute_query("MATCH (n:GuardProbe) RETURN count(n) AS c").records[0]["c"] == 0


@pytest.mark.neo4j
@needs_neo4j
def test_timeout_is_enforced_server_side():
    slow = "UNWIND range(1, 30000) AS a UNWIND range(1, 30000) AS b WITH a, b WHERE a * b = -1 RETURN count(*) AS c"
    with get_driver() as d:
        t0 = time.perf_counter()
        with pytest.raises(ClientError):
            run_read_only(d, slow, timeout=0.5)
        assert time.perf_counter() - t0 < 5


@pytest.mark.neo4j
@needs_neo4j
def test_row_limit_and_params():
    with get_driver() as d:
        rows = run_read_only(d, "UNWIND range(1, 1000) AS i RETURN i", limit=7)
        assert len(rows) == 7
        assert run_read_only(d, "RETURN $x AS x", x=3) == [{"x": 3}]
