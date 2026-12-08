"""Stage 5: executor. Runs a DAG of nodes; nodes whose dependencies are done run in parallel."""
from __future__ import annotations

import asyncio
from typing import Awaitable, Callable

from .schemas import Node, NodeTrace

Handler = Callable[[Node, dict], Awaitable[NodeTrace]]


class DAGError(ValueError):
    pass


def topo_levels(nodes: list[Node], completed: set[str] | None = None) -> list[list[Node]]:
    """Group nodes into waves; every node's deps are in an earlier wave (or already completed)."""
    by_id = {n.id: n for n in nodes}
    done: set[str] = set(completed or ())
    for n in nodes:
        for d in n.deps:
            if d not in by_id and d not in done:
                raise DAGError(f"node {n.id} depends on unknown node {d}")
    levels: list[list[Node]] = []
    remaining = list(nodes)
    while remaining:
        ready = [n for n in remaining if all(d in done for d in n.deps)]
        if not ready:
            raise DAGError("cycle in plan")
        levels.append(ready)
        done.update(n.id for n in ready)
        remaining = [n for n in remaining if n.id not in done]
    return levels


async def run_dag(nodes: list[Node], handlers: dict[str, Handler], ctx: dict,
                  emit: Callable[[dict], Awaitable[None]] | None = None,
                  timeout_s: float = 60.0, completed: set[str] | None = None) -> list[NodeTrace]:
    traces: list[NodeTrace] = []

    async def run_one(node: Node) -> NodeTrace:
        if emit:
            await emit({"event": "node_start", "node": {"id": node.id, "type": node.type, "deps": node.deps,
                                                        "params": node.params}})
        try:
            tr = await asyncio.wait_for(handlers[node.type](node, ctx), timeout=timeout_s)
        except Exception as exc:  # a failed node never crashes the request
            tr = NodeTrace(id=node.id, type=node.type, label=node.type, status="error",
                           deps=node.deps, detail={"error": str(exc)[:300]})
        tr.deps = node.deps
        if emit:
            await emit({"event": "node_end", "node": tr.model_dump()})
        return tr

    for level in topo_levels(nodes, completed):
        traces.extend(await asyncio.gather(*(run_one(n) for n in level)))
    return traces
