"""Read-only Cypher execution shared by every system that runs model-written queries.

Two barriers:
1. ``check_read_only`` refuses write clauses. It tokenises in ONE left-to-right pass, so string
   literals, backtick names and comments are recognised in order: a ``//`` inside a string cannot hide
   a clause, and a ``SET`` inside a string or a property named ``set`` is not a false alarm.
2. ``run_read_only`` runs the query in a read transaction (the server refuses writes) with a real
   server-side timeout and a row limit.
"""

from __future__ import annotations

import re
from typing import Any

from neo4j import READ_ACCESS, Driver, unit_of_work

QUERY_TIMEOUT_S = 15.0
ROW_LIMIT = 200

FORBIDDEN = frozenset({
    "CREATE", "MERGE", "DELETE", "DETACH", "SET", "REMOVE", "DROP", "FOREACH", "LOAD", "GRANT", "DENY",
    "REVOKE", "ALTER", "RENAME", "START", "STOP", "TERMINATE", "USE", "FINISH",
})
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def strip_literals(cypher: str) -> str:
    """Replace string literals with '' and backtick names with `x`, drop comments. One pass, in order."""
    out: list[str] = []
    i, n = 0, len(cypher)
    while i < n:
        ch = cypher[i]
        two = cypher[i:i + 2]
        if two == "//":
            j = cypher.find("\n", i)
            i = n if j == -1 else j
            out.append(" ")
        elif two == "/*":
            j = cypher.find("*/", i + 2)
            i = n if j == -1 else j + 2
            out.append(" ")
        elif ch in "'\"`":
            j = i + 1
            while j < n and cypher[j] != ch:
                j += 2 if cypher[j] == "\\" else 1
            out.append("`x`" if ch == "`" else "''")
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def check_read_only(cypher: str) -> str | None:
    """None if the query looks read-only, else the reason it is refused."""
    if not cypher or not cypher.strip():
        return "empty query"
    code = strip_literals(cypher)
    if ";" in code.strip().rstrip(";"):
        return "multiple statements are not allowed"
    for m in _WORD.finditer(code):
        word = m.group(0).upper()
        prev = code[:m.start()].rstrip()[-1:]
        if prev == ".":  # property access or namespaced function: n.set, db.labels
            continue
        if word in FORBIDDEN:
            return f"write or admin clause {word} is not allowed"
        if word == "CALL" and not code[m.end():].lstrip().startswith("{"):
            return "procedure calls are not allowed (CALL { ... } subqueries are)"
        if word == "APOC":
            return "APOC procedures and functions are not allowed"
    if not re.search(r"\bRETURN\b", code, re.IGNORECASE):
        return "the query has no RETURN"
    return None


def run_read_only(driver: Driver, cypher: str, timeout: float = QUERY_TIMEOUT_S,
                  limit: int = ROW_LIMIT, **params: Any) -> list[dict[str, Any]]:
    """Rows as dicts. Raises PermissionError if refused, neo4j errors on failure or timeout."""
    reason = check_read_only(cypher)
    if reason:
        raise PermissionError(reason)

    @unit_of_work(timeout=timeout)
    def work(tx):
        result = tx.run(cypher.strip().rstrip(";"), params)
        rows = []
        for record in result:
            rows.append(record.data())
            if len(rows) >= limit:
                break
        result.consume()
        return rows

    with driver.session(default_access_mode=READ_ACCESS) as session:
        return session.execute_read(work)
