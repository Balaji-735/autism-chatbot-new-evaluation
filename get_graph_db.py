"""
Neo4j database connection helper for Graph RAG.
"""
from dotenv import load_dotenv

# Must run before NEO4J_* are read — importers (e.g. api_server) often import this module
# before their own load_dotenv() runs.
load_dotenv()

import base64
import json
import os
import time
from http.client import IncompleteRead
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request
from neo4j import GraphDatabase
from typing import Optional


# Neo4j connection settings (can be overridden via environment variables)
NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
# Aura often provides NEO4J_USERNAME (instance id); local installs use NEO4J_USER=neo4j
NEO4J_USER = os.getenv("NEO4J_USER") or os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "123456789")
# Neo4j 4+ / Aura: logical database name (Aura copy-paste often matches instance id)
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE") or None


def _driver_config():
    """Neo4j driver kwargs (e.g. shorter timeout when debugging blocked networks)."""
    cfg = {}
    raw = os.getenv("NEO4J_CONNECTION_TIMEOUT")
    if raw:
        try:
            cfg["connection_timeout"] = float(raw)
        except ValueError:
            pass
    return cfg


def _neo4j_disabled() -> bool:
    return os.getenv("NEO4J_DISABLED", "").lower() in ("1", "true", "yes")


def _neo4j_http_api_enabled() -> bool:
    return os.getenv("NEO4J_HTTP_API", "").lower() in ("1", "true", "yes")


# Singleton driver instance
_driver: Optional[GraphDatabase.driver] = None
# URI that actually worked (neo4j+s vs bolt+s) — used on reconnect
_effective_uri: Optional[str] = None


class HttpNeo4jNode:
    def __init__(self, payload: dict):
        self.element_id = payload.get("elementId")
        self.labels = payload.get("labels", [])
        self.properties = payload.get("properties", {})

    def __getitem__(self, key):
        return self.properties[key]

    def get(self, key, default=None):
        return self.properties.get(key, default)

    def __contains__(self, key):
        return key in self.properties


class HttpNeo4jRelationship:
    def __init__(self, payload: dict):
        self.element_id = payload.get("elementId")
        self.start_node_element_id = payload.get("startNodeElementId")
        self.end_node_element_id = payload.get("endNodeElementId")
        self.type = payload.get("type", "")
        self.properties = payload.get("properties", {})

    def __getitem__(self, key):
        return self.properties[key]

    def get(self, key, default=None):
        return self.properties.get(key, default)

    def __contains__(self, key):
        return key in self.properties


class HttpNeo4jPath:
    def __init__(self, payload: list):
        converted = [_convert_http_value(item) for item in payload]
        self.nodes = [item for item in converted if isinstance(item, HttpNeo4jNode)]
        self.relationships = [item for item in converted if isinstance(item, HttpNeo4jRelationship)]


class HttpNeo4jResult:
    def __init__(self, fields: list, values: list):
        self._records = []
        for row in values:
            record = {
                field: _convert_http_value(value)
                for field, value in zip(fields, row)
            }
            self._records.append(record)

    def __iter__(self):
        return iter(self._records)

    def single(self):
        return self._records[0] if self._records else None

    def data(self):
        return list(self._records)


def _convert_http_value(value):
    if isinstance(value, list):
        if value and all(isinstance(item, dict) for item in value):
            path_like = any("labels" in item for item in value) and any("type" in item for item in value)
            if path_like:
                return HttpNeo4jPath(value)
        return [_convert_http_value(item) for item in value]
    if isinstance(value, dict):
        if "labels" in value and "properties" in value:
            return HttpNeo4jNode(value)
        if "type" in value and "startNodeElementId" in value and "endNodeElementId" in value:
            return HttpNeo4jRelationship(value)
        return {key: _convert_http_value(item) for key, item in value.items()}
    return value


def _http_query_retries() -> int:
    raw = os.getenv("NEO4J_HTTP_QUERY_RETRIES", "3")
    try:
        return max(1, min(8, int(raw)))
    except ValueError:
        return 3


def _is_retriable_http_error(exc: BaseException) -> bool:
    if isinstance(exc, json.JSONDecodeError):
        return False
    if isinstance(exc, IncompleteRead):
        return True
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, (ConnectionResetError, BrokenPipeError, OSError)):
        return True
    if isinstance(exc, urllib_error.URLError):
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, IncompleteRead):
            return True
        r = str(reason).lower()
        if "timed out" in r or "timeout" in r or "handshake" in r:
            return True
        if "connection" in r and ("reset" in r or "aborted" in r or "refused" in r):
            return True
    return False


class HttpNeo4jSession:
    def __init__(self, driver, database=None):
        self._driver = driver
        self._database = database or driver.database

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def run(self, statement, parameters=None):
        payload = {"statement": statement}
        if parameters:
            payload["parameters"] = parameters
        body = json.dumps(payload).encode("utf-8")
        endpoint = self._driver.query_endpoint(self._database)
        retries = _http_query_retries()
        last_exc: Optional[BaseException] = None

        for attempt in range(retries):
            req = urllib_request.Request(
                endpoint,
                data=body,
                method="POST",
                headers={
                    "Authorization": self._driver.authorization_header,
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
            )
            try:
                with urllib_request.urlopen(req, timeout=self._driver.timeout) as response:
                    raw_bytes = response.read()
                parsed = json.loads(raw_bytes.decode("utf-8"))
                data = parsed.get("data", {})
                return HttpNeo4jResult(data.get("fields", []), data.get("values", []))
            except urllib_error.HTTPError as exc:
                details = exc.read().decode("utf-8", errors="replace")
                try:
                    err_payload = json.loads(details)
                    errors = err_payload.get("errors") or []
                    if errors:
                        message = errors[0].get("message", details)
                        code = errors[0].get("code", "Neo4j.HttpError")
                        raise RuntimeError(f"{code}: {message}") from exc
                except json.JSONDecodeError:
                    pass
                raise RuntimeError(f"Neo4j HTTP API error {exc.code}: {details}") from exc
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= retries or not _is_retriable_http_error(exc):
                    reason = getattr(exc, "reason", exc)
                    raise RuntimeError(f"Neo4j HTTP API connection failed: {reason}") from exc
                time.sleep(min(8.0, 1.5 * (2**attempt)))

        raise RuntimeError(f"Neo4j HTTP API connection failed: {last_exc}")


class HttpNeo4jDriver:
    def __init__(self, uri: str, user: str, password: str, database: Optional[str], timeout: float):
        self.uri = uri
        self.user = user
        self.password = password
        self.database = database
        self.timeout = timeout
        token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
        self.authorization_header = f"Basic {token}"
        self._base_url = _http_base_url_from_neo4j_uri(uri)

    def session(self, database=None):
        return HttpNeo4jSession(self, database=database)

    def verify_connectivity(self):
        with self.session(database=self.database) as session:
            result = session.run("RETURN 1 as test")
            row = result.single()
            if not row or row.get("test") != 1:
                raise RuntimeError("Neo4j HTTP API connectivity check failed")

    def query_endpoint(self, database=None):
        db_name = database or self.database or "neo4j"
        return f"{self._base_url}/db/{urllib_parse.quote(db_name)}/query/v2"

    def close(self):
        return None


def _http_base_url_from_neo4j_uri(uri: str) -> str:
    override = (os.getenv("NEO4J_HTTP_BASE_URL") or "").strip()
    if override:
        return override.rstrip("/")

    parsed = urllib_parse.urlparse(uri)
    host = parsed.hostname or ""
    if not host:
        raise ValueError("Cannot derive Neo4j HTTP base URL from NEO4J_URI")

    secure = parsed.scheme.endswith("+s")
    scheme = "https" if secure else "http"
    port = parsed.port
    if port == 7687:
        port = 443 if secure else 7474

    if port and not (secure and port == 443) and not (not secure and port == 80):
        return f"{scheme}://{host}:{port}"
    return f"{scheme}://{host}"


def _bolt_direct_uri(uri: str) -> str:
    """Direct Bolt, no routing table — fixes 'Unable to retrieve routing information' for many Aura/network setups."""
    if uri.startswith("neo4j+s://"):
        return "bolt+s://" + uri[len("neo4j+s://") :]
    if uri.startswith("neo4j://"):
        return "bolt://" + uri[len("neo4j://") :]
    return uri


def _candidate_uris() -> list:
    """Order: optional direct-only mode, then saved working URI, then try Aura-appropriate URIs."""
    uri = (NEO4J_URI or "").strip()
    prefer_direct = os.getenv("NEO4J_USE_DIRECT_BOLT", "").lower() in ("1", "true", "yes")
    direct = _bolt_direct_uri(uri)
    if prefer_direct:
        return [direct if direct != uri else uri]
    seen = set()
    out = []
    if _effective_uri and _effective_uri not in seen:
        seen.add(_effective_uri)
        out.append(_effective_uri)
    # Aura: try bolt+s before neo4j+s — routing often fails or times out with "Unable to retrieve routing information"
    is_aura = "databases.neo4j.io" in uri
    if is_aura and direct != uri:
        order = (direct, uri)
    else:
        order = (uri, direct)
    for u in order:
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


def graph_session(driver):
    """Open a session on NEO4J_DATABASE when set (required for many Aura setups), else default."""
    if NEO4J_DATABASE:
        return driver.session(database=NEO4J_DATABASE)
    return driver.session()


def get_graph_db():
    """
    Get or create Neo4j database driver (singleton pattern).
    Returns None if connection cannot be established.
    """
    global _driver, _effective_uri
    if _driver is None:
        if _neo4j_disabled():
            print("[INFO] NEO4J_DISABLED=1 — graph database connection skipped.")
            return None
        if _neo4j_http_api_enabled():
            # HTTP Query API often returns large JSON blobs; default read timeout higher than Bolt.
            http_timeout = (os.getenv("NEO4J_HTTP_TIMEOUT") or "").strip()
            conn_timeout = (os.getenv("NEO4J_CONNECTION_TIMEOUT") or "").strip()
            if http_timeout:
                timeout = float(http_timeout)
            elif conn_timeout:
                timeout = float(conn_timeout)
            else:
                timeout = 180.0
            try:
                http_driver = HttpNeo4jDriver(
                    NEO4J_URI,
                    NEO4J_USER,
                    NEO4J_PASSWORD,
                    NEO4J_DATABASE,
                    timeout,
                )
                http_driver.verify_connectivity()
                _driver = http_driver
                _effective_uri = http_driver.query_endpoint(NEO4J_DATABASE)
                print(f"[OK] Connected to Neo4j via HTTP Query API at {_effective_uri}")
                return _driver
            except Exception as e:
                print(f"[ERROR] Could not connect to Neo4j via HTTP Query API: {e}")
                print("\nCheck NEO4J_URI, NEO4J_USER or NEO4J_USERNAME, NEO4J_PASSWORD, and optional NEO4J_DATABASE in your .env file.")
                print("  HTTP Query API uses HTTPS :443 on Aura. Enable it with NEO4J_HTTP_API=1.")
                print("  Optional override: NEO4J_HTTP_BASE_URL=https://<host>")
                print(f"\nConnection details:")
                print(f"  URI: {NEO4J_URI}")
                print(f"  User: {NEO4J_USER}")
                print(f"  Database: {NEO4J_DATABASE or 'neo4j'}")
                _driver = None
                return None
        last_err: Optional[Exception] = None
        drv_cfg = _driver_config()
        try:
            for uri in _candidate_uris():
                d = None
                try:
                    d = GraphDatabase.driver(uri, auth=(NEO4J_USER, NEO4J_PASSWORD), **drv_cfg)
                    d.verify_connectivity()
                    _driver = d
                    _effective_uri = uri
                    if uri != NEO4J_URI.strip():
                        print(f"[OK] Connected to Neo4j at {uri} (fallback: routing URI was unreachable)")
                    else:
                        print(f"[OK] Connected to Neo4j at {uri}")
                    return _driver
                except Exception as e:
                    last_err = e
                    if d is not None:
                        try:
                            d.close()
                        except Exception:
                            pass
            raise last_err if last_err else RuntimeError("No Neo4j URI candidates")
        except Exception as e:
            msg = str(e).lower()
            print(f"[ERROR] Could not connect to Neo4j: {e}")
            if "timed out" in msg or "time out" in msg:
                _uri = (NEO4J_URI or "").strip()
                _host = _uri.split("://", 1)[-1].split("/", 1)[0] if "://" in _uri else _uri or "<host from NEO4J_URI>"
                print(
                    "\n[NETWORK] TCP to port 7687 never completed — Bolt is blocked or unreachable from this machine.\n"
                    f"  • In PowerShell: Test-NetConnection {_host} -Port 7687\n"
                    "  • Try: different Wi‑Fi, mobile hotspot, VPN off (or on), Windows Firewall allow Python, corporate proxy bypass\n"
                    "  • Aura browser/Query API uses HTTPS :443 and can work while Bolt :7687 is blocked — this app needs Bolt unless you reimplement the graph layer\n"
                    "  • Run the API on a cloud VM that can reach Aura, or use local Neo4j / tunnel if you cannot open 7687\n"
                    "  • Optional while developing: NEO4J_DISABLED=1 (Vector RAG only; /api/query-graph stays unavailable)"
                )
            print("\nCheck NEO4J_URI, NEO4J_USER or NEO4J_USERNAME, NEO4J_PASSWORD, and optional NEO4J_DATABASE in your .env file.")
            print("  If you see 'Unable to retrieve routing information' with Aura, set NEO4J_URI=bolt+s://....databases.neo4j.io")
            print("  or add NEO4J_USE_DIRECT_BOLT=1 (this app will try bolt+s after neo4j+s).")
            print("  Local: bolt://localhost:7687 or neo4j://127.0.0.1:7687")
            print("  Neo4j Aura: copy the URI from the Aura console (usually neo4j+s://xxxx.databases.neo4j.io)")
            print("Other options:")
            print("  1. Neo4j Desktop: https://neo4j.com/download/")
            print("  2. Docker: docker run -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:latest")
            print(f"\nConnection details:")
            print(f"  URI: {NEO4J_URI}")
            print(f"  User: {NEO4J_USER}")
            print(f"  Password: {'*' * len(NEO4J_PASSWORD)}")
            _driver = None
            return None
    
    # Verify connection is still alive
    try:
        _driver.verify_connectivity()
    except Exception:
        # Connection lost, recreate it
        try:
            _driver.close()
        except Exception:
            pass
        _driver = None
        return get_graph_db()  # Recursively try to reconnect
    
    return _driver


def close_graph_db():
    """Close the Neo4j driver connection."""
    global _driver, _effective_uri
    if _driver is not None:
        _driver.close()
        _driver = None
    _effective_uri = None


def clear_graph():
    """Clear all nodes and relationships from the graph."""
    driver = get_graph_db()
    if driver is None:
        raise ConnectionError("Cannot clear graph: Neo4j is not connected. Please start Neo4j first.")
    with graph_session(driver) as session:
        session.run("MATCH (n) DETACH DELETE n")
        print("Graph cleared successfully")


if __name__ == "__main__":
    # Test connection
    db = get_graph_db()
    if db:
        with graph_session(db) as session:
            result = session.run("RETURN 1 as test")
            print("Neo4j connection test:", result.single()["test"])
