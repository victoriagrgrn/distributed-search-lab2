"""Paired simulation of Kademlia FIND_VALUE and bounded ping-pong flooding."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gzip
import heapq
import json
from pathlib import Path
import random

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


SCENARIOS = ("stable", "churn", "mass")


@dataclass(frozen=True)
class Config:
    nodes: int
    failure_fraction: float
    lookups: int
    seeds: list[int]
    duration_s: int
    epoch_s: int
    window_s: int
    event_s: int
    churn_rotation: int
    mass_first_return_s: int
    mass_return_every_s: int
    extra_links_per_node: int
    edge_delay_ms: int
    node_processing_ms: int
    key_count: int
    replicas: int
    bucket_size: int
    parallelism: int
    rpc_timeout_ms: int
    lookup_timeout_ms: int
    refresh_interval_s: int
    flood_ttl: int
    recovery_tolerance_pp: float

    @property
    def offline(self) -> int:
        return round(self.nodes * self.failure_fraction)

    def validate(self) -> None:
        if not (0 < self.offline < self.nodes and 0 < self.churn_rotation <= self.offline):
            raise ValueError("Invalid failure and rotation settings")
        if not (0 < self.parallelism <= self.bucket_size and 0 < self.replicas <= self.nodes):
            raise ValueError("Invalid Kademlia settings")
        aligned = (self.duration_s, self.window_s, self.event_s, self.mass_first_return_s,
                   self.mass_return_every_s, self.refresh_interval_s)
        if any(seconds % self.epoch_s for seconds in aligned) or self.event_s % self.window_s:
            raise ValueError("Failure, refresh and window boundaries must align")
        if 2 * self.edge_delay_ms * self.flood_ttl + self.node_processing_ms > self.lookup_timeout_ms:
            raise ValueError("Flood TTL exceeds the shared lookup deadline")


@dataclass(frozen=True)
class Result:
    success: bool
    hops: int | None
    latency_ms: int
    messages: int
    transport_hops: int | None


def transport_graph(cfg: Config, rng: random.Random) -> csr_matrix:
    """An undirected ring plus two uniformly chosen links per site."""
    edges = {tuple(sorted((site, (site + 1) % cfg.nodes))) for site in range(cfg.nodes)}
    for site in range(cfg.nodes):
        count = 0
        while count < cfg.extra_links_per_node:
            other = rng.randrange(cfg.nodes)
            edge = tuple(sorted((site, other)))
            if site != other and edge not in edges:
                edges.add(edge)
                count += 1
    left, right = np.asarray(sorted(edges), dtype=np.int32).T
    rows = np.concatenate((left, right))
    cols = np.concatenate((right, left))
    return csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(cfg.nodes, cfg.nodes))


def workload(cfg: Config, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0, cfg.duration_s, size=cfg.lookups))
    key_ids = rng.choice(1 << 32, size=cfg.key_count, replace=False).astype(np.uint32)
    keys = rng.integers(0, cfg.key_count, cfg.lookups)
    source_candidates = rng.integers(0, cfg.nodes, cfg.lookups)
    return times, keys, source_candidates, key_ids


def online_history(cfg: Config, scenario: str, seed: int) -> list[np.ndarray]:
    """Snapshots are used for the whole duration of each lookup."""
    rng = random.Random(seed)
    universe = set(range(cfg.nodes))
    offline = set(rng.sample(sorted(universe), cfg.offline)) if scenario == "churn" else set()
    mass_order: list[int] = []
    snapshots = []
    for time_s in range(0, cfg.duration_s, cfg.epoch_s):
        if scenario == "churn" and time_s:
            replacing = cfg.offline if time_s == cfg.event_s else cfg.churn_rotation
            restored = set(rng.sample(sorted(offline), replacing))
            lost = set(rng.sample(sorted(universe - offline), replacing))
            offline = (offline - restored) | lost
        if scenario == "mass":
            if time_s == cfg.event_s:
                mass_order = rng.sample(sorted(universe), cfg.offline)
                offline = set(mass_order)
            elif time_s >= cfg.mass_first_return_s:
                since_return = time_s - cfg.mass_first_return_s
                if since_return % cfg.mass_return_every_s == 0:
                    batch = mass_order[:cfg.churn_rotation]
                    offline.difference_update(batch)
                    del mass_order[:cfg.churn_rotation]
        alive = np.ones(cfg.nodes, dtype=bool)
        alive[list(offline)] = False
        snapshots.append(alive)
    return snapshots


def replica_locations(node_ids: list[int], key_ids: np.ndarray, count: int) -> np.ndarray:
    distances = key_ids[:, None] ^ np.asarray(node_ids, dtype=np.uint32)[None, :]
    closest = np.argpartition(distances, count - 1, axis=1)[:, :count]
    order = np.take_along_axis(distances, closest, axis=1).argsort(axis=1)
    return np.take_along_axis(closest, order, axis=1)


class Kademlia:
    def __init__(self, cfg: Config, node_ids: list[int], underlay_dist: np.ndarray, seed: int):
        self.cfg = cfg
        self.ids = node_ids
        self.dist = underlay_dist
        self.buckets: list[dict[int, dict[int, None]]] = [dict() for _ in node_ids]
        self.refresh_offsets = [0] * len(node_ids)
        rng = random.Random(seed)
        for owner in range(len(node_ids)):
            contacts = list(range(len(node_ids)))
            rng.shuffle(contacts)
            for peer in contacts:
                self.observe(owner, peer)

    def bucket_for(self, owner: int, peer: int) -> int:
        return (self.ids[owner] ^ self.ids[peer]).bit_length() - 1

    def observe(self, owner: int, peer: int) -> None:
        if owner == peer:
            return
        bucket = self.buckets[owner].setdefault(self.bucket_for(owner, peer), {})
        if peer in bucket:
            del bucket[peer]
        if len(bucket) < self.cfg.bucket_size:
            bucket[peer] = None

    def entries(self, owner: int) -> list[int]:
        return [peer for bucket in self.buckets[owner].values() for peer in bucket]

    def nearest(self, owner: int, key: int) -> list[int]:
        ids = self.ids
        return heapq.nsmallest(self.cfg.bucket_size, self.entries(owner), key=lambda peer: ids[peer] ^ key)

    def mean_state(self, alive: np.ndarray) -> float:
        return float(np.mean([sum(map(len, self.buckets[int(owner)].values())) for owner in np.flatnonzero(alive)]))

    def refresh(self, alive: np.ndarray, epoch: int) -> int:
        """Probe one contact per scheduled node and try to refill a failed bucket."""
        sent = 0
        period = self.cfg.refresh_interval_s // self.cfg.epoch_s
        for owner in range(epoch % period, len(self.ids), period):
            if not alive[owner]:
                continue
            peers = self.entries(owner)
            if not peers:
                continue
            slot = self.refresh_offsets[owner] % len(peers)
            suspect = peers[slot]
            self.refresh_offsets[owner] += 1
            sent += 1
            if alive[suspect]:
                sent += 1
                self.observe(owner, suspect)
                self.observe(suspect, owner)
                continue
            missing = self.bucket_for(owner, suspect)
            del self.buckets[owner][missing][suspect]
            helper = next((peer for peer in peers if peer != suspect), None)
            if helper is None:
                continue
            sent += 1
            if not alive[helper]:
                continue
            sent += 1
            self.observe(helper, owner)
            for candidate in self.nearest(helper, self.ids[suspect]):
                if candidate != owner and candidate != suspect and self.bucket_for(owner, candidate) == missing:
                    self.observe(owner, candidate)
        return sent

    def lookup(self, origin: int, key: int, holders: tuple[int, ...], alive: np.ndarray) -> Result:
        if origin in holders:
            return Result(True, 0, 0, 0, 0)

        ids = self.ids
        cfg = self.cfg
        depths = dict.fromkeys(self.entries(origin), 1)
        queried: set[int] = {origin}
        failed: set[int] = set()
        events: list[tuple[int, int]] = []
        sent = 0
        now = 0
        while now < cfg.lookup_timeout_ms:
            slots = cfg.parallelism - len(events)
            if slots:
                shortlist = heapq.nsmallest(
                    cfg.bucket_size, (peer for peer in depths if peer not in failed),
                    key=lambda peer: ids[peer] ^ key,
                )
                for peer in [peer for peer in shortlist if peer not in queried][:slots]:
                    queried.add(peer)
                    sent += 1
                    if alive[peer]:
                        one_way = int(self.dist[origin, peer]) * cfg.edge_delay_ms
                        reply_time = now + one_way + cfg.node_processing_ms
                        if reply_time <= cfg.lookup_timeout_ms:
                            sent += 1
                        heapq.heappush(events, (reply_time + one_way, peer))
                        self.observe(peer, origin)
                    else:
                        heapq.heappush(events, (now + cfg.rpc_timeout_ms, peer))
            if not events:
                break
            now, peer = heapq.heappop(events)
            if now > cfg.lookup_timeout_ms:
                break
            if not alive[peer]:
                failed.add(peer)
                continue
            self.observe(origin, peer)
            if peer in holders:
                return Result(True, depths[peer], now, sent, int(self.dist[origin, peer]))
            next_depth = depths[peer] + 1
            for candidate in self.nearest(peer, key):
                if candidate != origin and candidate not in depths:
                    depths[candidate] = next_depth
        return Result(False, None, min(now, cfg.lookup_timeout_ms), sent, None)


def flood_distances(graph: csr_matrix, alive: np.ndarray, sources: np.ndarray, ttl: int) -> np.ndarray:
    active_graph = graph.multiply(alive[:, None]).multiply(alive[None, :]).tocsr()
    active_graph.eliminate_zeros()
    return dijkstra(active_graph, directed=False, indices=sources, unweighted=True, limit=ttl)


def flood_lookup(
    cfg: Config, source: int, holders: tuple[int, ...], distances: np.ndarray, ping_count: int,
) -> Result:
    if source in holders:
        return Result(True, 0, 0, 0, 0)
    reply_hops = [int(distances[peer]) for peer in holders if np.isfinite(distances[peer])]
    if not reply_hops:
        return Result(False, None, cfg.lookup_timeout_ms, ping_count, None)
    hops = min(reply_hops)
    return Result(True, hops, 2 * hops * cfg.edge_delay_ms + cfg.node_processing_ms, ping_count + sum(reply_hops), hops)


def run(cfg: Config, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    query_file = destination / "lookups.csv.gz"
    state_file = destination / "maintenance.csv"
    with gzip.open(query_file, "wt", encoding="utf-8", newline="") as qfile, state_file.open("w", newline="") as sfile:
        queries = csv.writer(qfile)
        states = csv.writer(sfile)
        queries.writerow(("seed", "scenario", "algorithm", "request", "time_s", "success", "hops", "latency_ms", "messages", "transport_hops", "active_replicas"))
        states.writerow(("seed", "scenario", "algorithm", "time_s", "alive", "state_size", "maintenance_sent", "duration_s"))
        for seed in cfg.seeds:
            ids = random.Random(seed + 29).sample(range(1 << 32), cfg.nodes)
            graph = transport_graph(cfg, random.Random(seed + 1))
            static_paths = dijkstra(graph, directed=False, unweighted=True)
            degrees = np.diff(graph.indptr)
            times, key_indices, candidates, keys = workload(cfg, seed + 2)
            replicas = [tuple(map(int, replica)) for replica in replica_locations(ids, keys, cfg.replicas)]
            limits = np.searchsorted(times, np.arange(0, cfg.duration_s + 1, cfg.epoch_s))
            for scenario in SCENARIOS:
                kademlia = Kademlia(cfg, ids, static_paths, seed + 3)
                for epoch, alive in enumerate(online_history(cfg, scenario, seed + 4)):
                    start_s = epoch * cfg.epoch_s
                    active = np.flatnonzero(alive)
                    maintenance = kademlia.refresh(alive, epoch)
                    states.writerow((seed, scenario, "kademlia", start_s, len(active),
                                     f"{kademlia.mean_state(alive):.6f}", maintenance, cfg.epoch_s))
                    states.writerow((seed, scenario, "ping_pong", start_s, len(active),
                                     f"{degrees[active].mean():.6f}", 0, cfg.epoch_s))
                    first, last = limits[epoch:epoch + 2]
                    proposed = candidates[first:last]
                    source_nodes = np.where(alive[proposed], proposed, active[proposed % len(active)])
                    origins, inverse = np.unique(source_nodes, return_inverse=True)
                    if not len(origins):
                        continue
                    if len(active) == cfg.nodes:
                        baseline_paths = np.where(static_paths[origins] <= cfg.flood_ttl, static_paths[origins], np.inf)
                    else:
                        baseline_paths = flood_distances(graph, alive, origins, cfg.flood_ttl)
                    ping_counts = (baseline_paths < cfg.flood_ttl) @ (degrees - 1) + 1
                    for index, request in enumerate(range(first, last)):
                        origin = int(source_nodes[index])
                        key_index = int(key_indices[request])
                        key = int(keys[key_index])
                        holders = replicas[key_index]
                        row = inverse[index]
                        active_replicas = sum(bool(alive[peer]) for peer in holders)
                        results = (
                            ("kademlia", kademlia.lookup(origin, key, holders, alive)),
                            ("ping_pong", flood_lookup(cfg, origin, holders, baseline_paths[row], int(ping_counts[row]))),
                        )
                        for algorithm, result in results:
                            queries.writerow((seed, scenario, algorithm, request, f"{times[request]:.6f}",
                                              int(result.success), result.hops, result.latency_ms, result.messages,
                                              result.transport_hops, active_replicas))
                print(f"{seed} {scenario}: {cfg.lookups:,} paired requests", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("variant20.json"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    cfg = Config(**json.loads(args.config.read_text(encoding="utf-8")))
    cfg.validate()
    run(cfg, args.out)


if __name__ == "__main__":
    main()
