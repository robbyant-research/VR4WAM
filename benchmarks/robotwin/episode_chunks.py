# Copyright (c) 2026 The VR4WAM Authors.
# SPDX-License-Identifier: MIT

"""Seed-range chunks of RoboTwin evaluation units: records, merging and dispatch.

RoboTwin's episode loop (script/eval_policy.py in the RoboTwin checkout) evaluates a unit
(task, phase) on the first ``episodes`` candidate seeds >= origin = 100000 * (1 + eval seed)
that pass its expert check. A unit used to run as one process for 1-13 h: a stopped job lost
the whole unit, and a long unit could keep one GPU of an 8-GPU machine busy for hours while the
other GPUs sat idle.

Here a unit is split into chunks over disjoint candidate-seed ranges [lo, hi); a unit's last
chunk may instead be a tail that runs from lo until ``target`` seeds are accepted. A worker
(eval_policy_chunk.py) runs RoboTwin's own loop for one chunk and appends one JSON line per
candidate seed to the chunk's records.jsonl:

    {"seed": 4300003, "accepted": true, "success": false, "steps": 400, ...}
    {"seed": 4300004, "accepted": false, "reason": "expert_rejected", ...}

The unit result is the first ``episodes`` accepted seeds of the contiguous scanned prefix
[origin, frontier): the seeds an uninterrupted run would use, independent of how the range was
split or how often a chunk resumed after its last record. Instruction texts are drawn with
RoboTwin's unseeded Python ``random`` in every run, so per-episode texts were never
reproducible across runs; chunking does not add a new source of variation.

Pure Python (no RoboTwin, Hydra or torch): shared by the manager, the worker and the tests.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

CHUNKS_DIR = "chunks"
RECORDS = "records.jsonl"
END = "end.json"
STOP = "stop"
EPISODES_JSON = "episodes.json"
PHASE_CONFIG = {"clean": "demo_clean", "random": "demo_randomized"}
RESULT_FILE = {"clean": "_result_clean.txt", "random": "_result_random.txt"}
PRIOR_MINUTES_PER_100_STEPS = {"clean": 0.35, "random": 0.56}
PRIOR_ACCEPTANCE = 0.8
PRIOR_WEIGHT = 4  # pseudo-observations behind each prior
_NAME = re.compile(r"(\d+)-(?:(\d+)|n(\d+))")


def protocol_origin(eval_seed: int) -> int:
    """First candidate seed of RoboTwin's eval loop (``st_seed`` in script/eval_policy.py main)."""
    return 100000 * (1 + int(eval_seed))


def unit_dir(run_dir: Path, task: str, phase: str) -> Path:
    """The unit directory the legacy single-unit path also writes (<task>/<task_config>)."""
    return Path(run_dir) / task / PHASE_CONFIG[phase]


@dataclass(frozen=True)
class Chunk:
    """Candidate seeds [lo, hi) of one unit, or a tail from lo until ``target`` are accepted."""

    task: str
    phase: str
    lo: int
    hi: int | None = None
    target: int | None = None

    def __post_init__(self) -> None:
        if self.phase not in PHASE_CONFIG:
            raise ValueError(f"unknown phase {self.phase!r}")
        if (self.hi is None) == (self.target is None):
            raise ValueError("a chunk has either a seed bound (hi) or a tail target")
        if self.hi is not None and self.hi <= self.lo:
            raise ValueError(f"empty seed range [{self.lo}, {self.hi})")
        if self.target is not None and self.target <= 0:
            raise ValueError("a tail target must be positive")

    @property
    def name(self) -> str:
        return f"{self.lo}-{self.hi}" if self.hi is not None else f"{self.lo}-n{self.target}"

    @classmethod
    def from_name(cls, task: str, phase: str, name: str) -> Chunk:
        match = _NAME.fullmatch(name)
        if match is None:
            raise ValueError(f"not a chunk directory name: {name!r}")
        hi, target = match.group(2), match.group(3)
        return cls(task, phase, int(match.group(1)), hi=None if hi is None else int(hi),
                   target=None if target is None else int(target))

    def directory(self, run_dir: Path) -> Path:
        return unit_dir(run_dir, self.task, self.phase) / CHUNKS_DIR / self.name


def read_records(path: Path) -> list[dict]:
    """Records of one chunk; a truncated last line (a sync during a write) is ignored."""
    path = Path(path)
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = []
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise ValueError(f"{path}: corrupt record on line {index + 1}") from None
        if type(record.get("seed")) is not int or type(record.get("accepted")) is not bool:
            raise ValueError(f"{path}: record without an integer seed and boolean accepted: {line}")
        if record["accepted"] and type(record.get("success")) is not bool:
            raise ValueError(f"{path}: accepted record without a boolean success: {line}")
        records.append(record)
    return records


def chunk_progress(chunk: Chunk, records: list[dict]) -> tuple[int, int]:
    """(frontier, accepted): next unscanned seed and accepted seeds; records must cover [lo, frontier)."""
    seeds = sorted(record["seed"] for record in records)
    if seeds != list(range(chunk.lo, chunk.lo + len(seeds))):
        raise ValueError(f"chunk {chunk.task}/{chunk.phase}/{chunk.name}: records do not cover a seed prefix")
    frontier = chunk.lo + len(seeds)
    if chunk.hi is not None and frontier > chunk.hi:
        raise ValueError(f"chunk {chunk.task}/{chunk.phase}/{chunk.name}: record beyond its range")
    return frontier, sum(record["accepted"] for record in records)


def chunk_complete(chunk: Chunk, frontier: int, accepted: int) -> bool:
    return frontier >= chunk.hi if chunk.hi is not None else accepted >= chunk.target


@dataclass(frozen=True)
class UnitMerge:
    """The unit's view of all chunk records."""

    frontier: int  # first unscanned seed of the contiguous prefix from origin
    accepted: int  # accepted seeds in [origin, frontier)
    complete: bool
    seeds: tuple[int, ...]  # the first ``episodes`` accepted seeds, once complete
    success: tuple[bool, ...]
    discarded: int  # accepted seeds recorded but not used (beyond the first ``episodes``)


def merge_unit(records: Iterable[dict], origin: int, episodes: int) -> UnitMerge:
    by_seed: dict[int, dict] = {}
    for record in records:
        if record["seed"] in by_seed:
            raise ValueError(f"seed {record['seed']} recorded twice in one unit")
        by_seed[record["seed"]] = record
    frontier = origin
    while frontier in by_seed:
        frontier += 1
    accepted = [seed for seed in sorted(by_seed) if seed < frontier and by_seed[seed]["accepted"]]
    total = sum(record["accepted"] for record in by_seed.values())
    if len(accepted) < episodes:
        return UnitMerge(frontier, len(accepted), False, (), (), 0)
    used = accepted[:episodes]
    return UnitMerge(frontier, len(accepted), True, tuple(used),
                     tuple(by_seed[seed]["success"] for seed in used), total - episodes)


def estimate_rates(records: list[dict], *, phase: str, step_limit: int) -> tuple[float, float]:
    """(seconds per candidate seed, acceptance) of a unit, shrunk towards the C2R priors."""
    accepted = sum(record["accepted"] for record in records)
    acceptance = (accepted + PRIOR_WEIGHT * PRIOR_ACCEPTANCE) / (len(records) + PRIOR_WEIGHT)
    prior = 60.0 * PRIOR_MINUTES_PER_100_STEPS[phase] * step_limit / 100.0 * PRIOR_ACCEPTANCE
    times = defaultdict(list)  # consecutive records of one worker run are one candidate apart
    for record in records:
        if isinstance(record.get("time"), (int, float)) and record.get("run"):
            times[record["run"]].append(float(record["time"]))
    span = sum(max(stamps) - min(stamps) for stamps in times.values())
    gaps = sum(len(stamps) - 1 for stamps in times.values())
    return (span + PRIOR_WEIGHT * prior) / (gaps + PRIOR_WEIGHT), acceptance


def write_unit_result(run_dir: Path, task: str, phase: str, merge: UnitMerge, *, origin: int,
                      episodes: int, instruction_type: str, timestamp: str, chunks: list[str]) -> float:
    """RoboTwin's _result_<phase>.txt (what the manager and harvests read) plus episodes.json."""
    if not merge.complete:
        raise ValueError(f"{task}/{phase} has {merge.accepted} of {episodes} episodes")
    directory = unit_dir(run_dir, task, phase)
    directory.mkdir(parents=True, exist_ok=True)
    rate = sum(merge.success) / episodes
    (directory / RESULT_FILE[phase]).write_text(
        f"Timestamp: {timestamp}\n\nInstruction Type: {instruction_type}\n\n{rate}", encoding="utf-8")
    payload = {"task": task, "phase": phase, "origin": origin, "episodes": episodes,
               "successes": sum(merge.success), "success_rate": rate, "seeds": list(merge.seeds),
               "success": list(merge.success), "last_seed": merge.seeds[-1], "frontier": merge.frontier,
               "discarded_accepted": merge.discarded, "chunks": chunks}
    (directory / EPISODES_JSON).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return rate


def merge_record_sources(sources: list[Path], run_dir: Path) -> dict[str, int]:
    """Union the chunk records of earlier attempts (oldest first) into run_dir; first record per seed wins."""
    files: dict[Path, list[Path]] = defaultdict(list)
    for source in sources:
        for path in sorted(Path(source).glob(f"*/*/{CHUNKS_DIR}/*/{RECORDS}")):
            files[path.relative_to(source)].append(path)
    stats = {"files": 0, "records": 0, "duplicates": 0, "conflicts": 0}
    for relative, paths in sorted(files.items()):
        kept: dict[int, dict] = {}
        for path in paths:
            for record in read_records(path):
                previous = kept.setdefault(record["seed"], record)
                if previous is not record:
                    stats["duplicates"] += 1
                    keys = ("accepted", "success")
                    stats["conflicts"] += any(previous.get(key) != record.get(key) for key in keys)
        target = Path(run_dir) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(kept[seed], sort_keys=True) for seed in sorted(kept)]
        target.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
        stats["files"] += 1
        stats["records"] += len(lines)
    return stats


@dataclass
class _Unit:
    task: str
    phase: str
    step_limit: int
    chunks: dict[str, Chunk] = field(default_factory=dict)
    records: dict[str, list[dict]] = field(default_factory=dict)


class ChunkScheduler:
    """Chooses the chunk each free worker runs next; all chunks of a unit stay in one manager.

    A free worker gets, from the unit with the most estimated remaining work: an idle incomplete
    chunk (resumed or retried) first, else a new range of about ``chunk_seconds`` right after the
    unit's last range, sized down to the episodes still expected to be missing. When nothing of a
    unit is running and its remaining work fits one chunk, a tail finishes it exactly.
    """

    def __init__(self, units: list[tuple[str, str]], *, run_dir: Path, origin: int, episodes: int,
                 chunk_seconds: float, step_limits: dict[str, int], tail_factor: float = 1.25):
        if episodes <= 0 or chunk_seconds <= 0:
            raise ValueError("episodes and chunk_seconds must be positive")
        self.run_dir = Path(run_dir)
        self.origin, self.episodes = int(origin), int(episodes)
        self.chunk_seconds, self.tail_factor = float(chunk_seconds), float(tail_factor)
        self.units = {(task, phase): _Unit(task, phase, int(step_limits.get(task, 400))) for task, phase in units}
        self.running: dict[tuple[str, str], set[str]] = {key: set() for key in self.units}
        self.complete: dict[tuple[str, str], UnitMerge] = {}

    def load(self) -> list[tuple[str, str]]:
        """Adopt chunk directories already on disk (resumed attempts), fill seed-range gaps and
        return the units those records already complete."""
        for key, unit in self.units.items():
            base = unit_dir(self.run_dir, *key) / CHUNKS_DIR
            found = sorted((Chunk.from_name(*key, path.name) for path in base.iterdir() if path.is_dir()),
                           key=lambda chunk: chunk.lo) if base.is_dir() else []
            position: int | None = self.origin
            for chunk in found:
                if position is None:
                    raise ValueError(f"{base}: a chunk follows an unfinished tail")
                if chunk.lo < position:
                    raise ValueError(f"{base}: overlapping chunks")
                if chunk.lo > position:  # e.g. a chunk whose records never reached the shared storage
                    gap = Chunk(*key, position, hi=chunk.lo)
                    unit.chunks[gap.name] = gap
                unit.chunks[chunk.name] = chunk
                frontier, accepted = self._read(unit, chunk)
                if chunk.hi is not None:
                    position = chunk.hi
                else:  # an unfinished tail must stay the unit's last chunk
                    position = frontier if chunk_complete(chunk, frontier, accepted) else None
        return self.refresh()

    def _read(self, unit: _Unit, chunk: Chunk) -> tuple[int, int]:
        records = read_records(chunk.directory(self.run_dir) / RECORDS)
        unit.records[chunk.name] = records
        return chunk_progress(chunk, records)

    def refresh(self) -> list[tuple[str, str]]:
        """Re-read every known chunk; return the units that just became complete."""
        newly = []
        for key, unit in self.units.items():
            for chunk in unit.chunks.values():
                self._read(unit, chunk)
            if key in self.complete:
                continue
            merge = self.merge(key)
            if merge.complete:
                self.complete[key] = merge
                newly.append(key)
        return newly

    def merge(self, key: tuple[str, str]) -> UnitMerge:
        unit = self.units[key]
        return merge_unit((record for records in unit.records.values() for record in records),
                          self.origin, self.episodes)

    def mark_running(self, chunk: Chunk) -> None:
        key = (chunk.task, chunk.phase)
        self.units[key].chunks.setdefault(chunk.name, chunk)
        self.running[key].add(chunk.name)

    def mark_idle(self, chunk: Chunk) -> None:
        self.running[(chunk.task, chunk.phase)].discard(chunk.name)

    def stop_requests(self) -> list[Chunk]:
        """Running chunks of complete units: their remaining seeds lie beyond the used episodes."""
        return [self.units[key].chunks[name] for key in self.complete for name in sorted(self.running[key])]

    def all_complete(self) -> bool:
        return len(self.complete) == len(self.units)

    def busy(self) -> bool:
        return any(self.running.values())

    def remaining_seconds(self, key: tuple[str, str]) -> float:
        if key in self.complete:
            return 0.0
        unit = self.units[key]
        seconds, acceptance = estimate_rates([r for rs in unit.records.values() for r in rs],
                                             phase=unit.phase, step_limit=unit.step_limit)
        return max(self._need(key, acceptance), 0.0) / acceptance * seconds

    def _need(self, key: tuple[str, str], acceptance: float) -> float:
        """Episodes still missing after all records plus the expected yield of running ranges."""
        unit = self.units[key]
        expected = 0.0
        for name, chunk in unit.chunks.items():
            frontier, accepted = chunk_progress(chunk, unit.records.get(name, []))
            expected += accepted
            if name in self.running[key]:
                expected += (chunk.hi - frontier) * acceptance if chunk.hi is not None else chunk.target - accepted
        return self.episodes - expected

    def _candidate(self, key: tuple[str, str]) -> Chunk | None:
        if key in self.complete:
            return None
        unit, running = self.units[key], self.running[key]
        progress = {name: chunk_progress(chunk, unit.records.get(name, [])) for name, chunk in unit.chunks.items()}
        idle = [chunk for name, chunk in unit.chunks.items()
                if name not in running and not chunk_complete(chunk, *progress[name])]
        if idle:
            return min(idle, key=lambda chunk: chunk.lo)
        if any(unit.chunks[name].hi is None for name in running):
            return None  # a running tail finishes this unit
        seconds, acceptance = estimate_rates([r for rs in unit.records.values() for r in rs],
                                             phase=unit.phase, step_limit=unit.step_limit)
        need = self._need(key, acceptance)
        if need < 0.5:
            return None
        lo = max((chunk.hi if chunk.hi is not None else progress[name][0] for name, chunk in unit.chunks.items()),
                 default=self.origin)
        if not running:
            # Every known chunk is complete, so [origin, lo) is scanned and ``need`` is exact.
            missing = self.episodes - sum(accepted for _, accepted in progress.values())
            if missing / acceptance * seconds <= self.tail_factor * self.chunk_seconds:
                return Chunk(unit.task, unit.phase, lo, target=missing)
        width = max(1, min(round(self.chunk_seconds / seconds), math.ceil(need / acceptance)))
        return Chunk(unit.task, unit.phase, lo, hi=lo + width)

    def next_assignment(self) -> Chunk | None:
        """The chunk for the next free worker, from the unit with the most remaining work."""
        best: tuple[float, Chunk] | None = None
        for key in self.units:
            chunk = self._candidate(key)
            if chunk is None:
                continue
            priority = self.remaining_seconds(key)
            if best is None or priority > best[0]:
                best = (priority, chunk)
        return None if best is None else best[1]
