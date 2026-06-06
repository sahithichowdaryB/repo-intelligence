"""Persist repository dependency graphs in Neo4j."""

from __future__ import annotations

from typing import Any, Protocol

from backend.core.config import Settings, load_settings


class GraphStore(Protocol):
    def save(self, graph: dict[str, Any]) -> None: ...

    def load(self, repo_path: str) -> dict[str, Any] | None: ...

    def clear(self, repo_path: str) -> None: ...


class InMemoryGraphStore:
    """Fallback store when Neo4j is disabled (e.g. unit tests)."""

    def __init__(self) -> None:
        self._graphs: dict[str, dict[str, Any]] = {}

    def save(self, graph: dict[str, Any]) -> None:
        self._graphs[graph["repo_path"]] = graph

    def load(self, repo_path: str) -> dict[str, Any] | None:
        return self._graphs.get(repo_path)

    def clear(self, repo_path: str) -> None:
        self._graphs.pop(repo_path, None)


class Neo4jGraphStore:
    """Store function nodes and CALLS / IMPORTS edges in Neo4j."""

    def __init__(self, cfg: Settings | None = None) -> None:
        self._cfg = cfg or load_settings()
        self._driver: Any = None

    @property
    def driver(self) -> Any:
        if self._driver is None:
            from neo4j import GraphDatabase

            self._driver = GraphDatabase.driver(
                self._cfg.neo4j_uri,
                auth=(self._cfg.neo4j_user, self._cfg.neo4j_password),
            )
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def save(self, graph: dict[str, Any]) -> None:
        repo_path = graph["repo_path"]
        self.clear(repo_path)

        with self.driver.session(database=self._cfg.neo4j_database) as session:
            session.execute_write(self._write_graph, graph)

    @staticmethod
    def _write_graph(tx: Any, graph: dict[str, Any]) -> None:
        repo_path = graph["repo_path"]
        tx.run(
            "MERGE (r:Repository {path: $repo_path}) SET r.updated_at = timestamp()",
            repo_path=repo_path,
        )

        for node in graph["nodes"]:
            tx.run(
                """
                MERGE (f:Function {id: $id})
                SET f.name = $name,
                    f.qualified_name = $qualified_name,
                    f.class_name = $class_name,
                    f.file_path = $file_path,
                    f.repo_path = $repo_path,
                    f.raw_calls = $raw_calls
                WITH f
                MATCH (r:Repository {path: $repo_path})
                MERGE (r)-[:DEFINES]->(f)
                """,
                id=node["id"],
                name=node["name"],
                qualified_name=node["qualified_name"],
                class_name=node.get("class_name"),
                file_path=node["file_path"],
                repo_path=repo_path,
                raw_calls=node.get("calls", []),
            )

        function_ids = {node["id"] for node in graph["nodes"]}
        for edge in graph["edges"]:
            if edge["type"] == "calls":
                if edge["target"] in function_ids:
                    tx.run(
                        """
                        MATCH (src:Function {id: $source, repo_path: $repo_path})
                        MATCH (tgt:Function {id: $target, repo_path: $repo_path})
                        MERGE (src)-[c:CALLS]->(tgt)
                        SET c.call = $call
                        """,
                        source=edge["source"],
                        target=edge["target"],
                        repo_path=repo_path,
                        call=edge.get("call", ""),
                    )
                else:
                    tx.run(
                        """
                        MATCH (src:Function {id: $source, repo_path: $repo_path})
                        MERGE (u:UnresolvedCall {name: $target, repo_path: $repo_path})
                        MERGE (src)-[c:CALLS]->(u)
                        SET c.call = $call
                        """,
                        source=edge["source"],
                        target=edge["target"],
                        repo_path=repo_path,
                        call=edge.get("call", ""),
                    )
            elif edge["type"] == "imports":
                tx.run(
                    """
                    MATCH (r:Repository {path: $repo_path})
                    MERGE (m:Module {name: $target, repo_path: $repo_path})
                    MERGE (r)-[i:IMPORTS {file_path: $source}]->(m)
                    """,
                    repo_path=repo_path,
                    source=edge["source"],
                    target=edge["target"],
                )

    def load(self, repo_path: str) -> dict[str, Any] | None:
        with self.driver.session(database=self._cfg.neo4j_database) as session:
            record = session.run(
                "MATCH (r:Repository {path: $repo_path}) RETURN r LIMIT 1",
                repo_path=repo_path,
            ).single()
            if record is None:
                return None

            nodes_result = session.run(
                """
                MATCH (:Repository {path: $repo_path})-[:DEFINES]->(f:Function)
                RETURN f.id AS id, f.name AS name, f.qualified_name AS qualified_name,
                       f.class_name AS class_name, f.file_path AS file_path,
                       f.raw_calls AS calls
                ORDER BY f.id
                """,
                repo_path=repo_path,
            )
            nodes = [dict(row) for row in nodes_result]

            edges: list[dict[str, Any]] = []
            calls_result = session.run(
                """
                MATCH (src:Function {repo_path: $repo_path})-[c:CALLS]->(tgt:Function {repo_path: $repo_path})
                RETURN src.id AS source, tgt.id AS target, c.call AS call
                """,
                repo_path=repo_path,
            )
            for row in calls_result:
                edges.append(
                    {
                        "source": row["source"],
                        "target": row["target"],
                        "type": "calls",
                        "call": row["call"] or "",
                    }
                )

            unresolved_result = session.run(
                """
                MATCH (src:Function {repo_path: $repo_path})-[c:CALLS]->(u:UnresolvedCall {repo_path: $repo_path})
                RETURN src.id AS source, u.name AS target, c.call AS call
                """,
                repo_path=repo_path,
            )
            for row in unresolved_result:
                edges.append(
                    {
                        "source": row["source"],
                        "target": row["target"],
                        "type": "calls",
                        "call": row["call"] or "",
                    }
                )

            imports_result = session.run(
                """
                MATCH (:Repository {path: $repo_path})-[i:IMPORTS]->(m:Module)
                RETURN i.file_path AS source, m.name AS target
                """,
                repo_path=repo_path,
            )
            for row in imports_result:
                edges.append(
                    {
                        "source": row["source"],
                        "target": row["target"],
                        "type": "imports",
                    }
                )

        return {
            "repo_path": repo_path,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": nodes,
            "edges": edges,
        }

    def clear(self, repo_path: str) -> None:
        with self.driver.session(database=self._cfg.neo4j_database) as session:
            session.run(
                """
                MATCH (n)
                WHERE n.repo_path = $repo_path OR n.path = $repo_path
                DETACH DELETE n
                """,
                repo_path=repo_path,
            )


def create_graph_store(cfg: Settings | None = None) -> GraphStore:
    cfg = cfg or load_settings()
    if cfg.neo4j_enabled:
        return Neo4jGraphStore(cfg)
    return InMemoryGraphStore()
