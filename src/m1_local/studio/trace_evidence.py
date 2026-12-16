"""Retrieve original HTIR evidence for each target step in a model window."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .trace_links import (
    Record, _HANDOFF, _NUMBERED_LINE, _OLD_CODE, _VIEW, _action, _copied_code,
    _corrects_failed_action, _dispatch_evidence, _edit_receipt, _failed_action, _path_reuse,
)

FIELDS = ("input", "output")
_WORD = re.compile(r"[a-z_][a-z_0-9]{3,}|\d+(?:\.\d+)+", re.I)
_FILE = re.compile(r"(?:[\w.-]+/)+[\w.-]+\.[\w-]+")
_LINE_NUMBER = re.compile(r"^\s*\d+\t")
_ACTION_FENCE = re.compile(r"^\x60{3}(?:view|str_replace|create|insert|bash|sh|python)\b")
_OUTCOME = re.compile(r"\b(?:ERROR|FAILED|KeyError|AssertionError|FormatError|Traceback)\b")
_FAILED_TEST = re.compile(r"^\s*FAILED\s+([\w./-]+\.py)::", re.M)
_RETRY_REASON = re.compile(r"\b(?:failure|failed|failing)\b", re.I)
_ORDER = re.compile(r"\b(?:before|after|first|then)\b", re.I)
_SIMPLE_READ = re.compile(r"(?:cat(?: -n)?|wc -l)\s+(/[\w./-]+)")
_LINE_COUNT = re.compile(r"\s*(\d+)\s+(/[\w./-]+)\s*")
_PYTEST_PATH = re.compile(r"\bpytest(?:\s+-[\w-]+)*\s+([\w./-]+\.py|[\w./-]+/)(?=\s|$)")
_THOUGHT_RECEIPT = "Your thought has been logged."
_EXCERPT_CHARS = 260


def _terms(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold()))


def _paths(text: str) -> set[str]:
    return {path.removeprefix("app/") for path in _FILE.findall(text)}


def _line_text(line: str) -> str:
    return _LINE_NUMBER.sub("", line).strip()


def _excerpt(lines: list[str], start: int) -> str:
    return "".join(lines[start:start + 4]).strip()[:_EXCERPT_CHARS].rstrip()


@dataclass(frozen=True)
class Excerpt:
    position: int
    field: str
    text: str


@dataclass(frozen=True)
class EvidenceWindow:
    prompt: str
    excerpts: dict[str, Excerpt]
    sources: dict[int, set[str]]
    targets: dict[int, set[str]]


class EvidenceIndex:
    def __init__(self, records: list[Record]):
        self.records = records
        self.content = [record["output"] or record["input"] for record in records]
        self.terms = [_terms(text) for text in self.content]
        self.paths = [_paths(text) for text in self.content]
        self.lines = [text.splitlines(keepends=True) for text in self.content]
        self.line_texts = [set(map(_line_text, lines)) for lines in self.lines]
        self.line_terms = [[_terms(line) for line in lines] for lines in self.lines]
        frequencies = Counter(term for terms in self.terms for term in terms)
        self.weights = {term: math.log1p(len(records) / count) for term, count in frequencies.items()}
        self.actors = [record["agent"] if record["role"] == "agent" else "" for record in records]
        self.actions = [_action(record) if record["role"] == "agent" else None for record in records]
        self.reads: dict[int, tuple[str, str]] = {}
        self.read_paths: dict[int, str] = {}
        self.read_code: dict[str, dict[int, list[tuple[int, str]]]] = {}
        for position, record in enumerate(records[1:], 1):
            if record["role"] != "tool":
                continue
            command = self.actions[position - 1]
            if command and command[0] in {"bash", "sh"} and (path := _SIMPLE_READ.fullmatch(command[1])):
                if record["output"] and not re.search(r"^\w+: .*?(?:no such file|permission denied)", record["output"], re.M | re.I):
                    self.read_paths[position] = path[1]
            if command and _dispatch_evidence(command, record):
                self.actors[position] = self.actors[position - 1]
                if command[0] == "view":
                    self.reads[position] = command
                    if path := _VIEW.match(command[1]):
                        self.read_paths[position] = path[1]
                        numbered = [(int(match[1]), match[2]) for line in self.lines[position]
                                    if (match := _NUMBERED_LINE.match(line.rstrip("\r\n")))]
                        if numbered:
                            self.read_code.setdefault(path[1], {})[position] = numbered

    def _equivalent_reads(self, target: int, path: str, old: list[str]) -> set[int]:
        if len([line for line in old if line]) < 2 or sum(map(len, old)) < 40:
            return set()
        return {source for source, code in self.read_code.get(path, {}).items()
                if source < target and _copied_code(code, old)}

    def independent_reads(self, source: int, target: int) -> bool:
        return source in self.reads and self.reads[source] == self.reads.get(target)

    def rejected_pair(self, source: int, target: int, kind: str) -> str:
        if any(self.records[position]["role"] == "tool"
               and self.records[position]["output"].strip() == _THOUGHT_RECEIPT for position in (source, target)):
            return "generic_receipt"
        if source in self.read_paths and self.read_paths[source] == self.read_paths.get(target):
            return "independent_reads"
        if (kind == "control" and self.records[source]["role"] == self.records[target]["role"] == "tool"
                and self.dispatches_tool(target - 1, target)):
            return "independent_execution"
        return ""

    def dispatches_tool(self, source: int, target: int) -> bool:
        if source < 0 or target != source + 1 or self.records[target]["role"] != "tool":
            return False
        action = self.actions[source]
        receipt = self.records[target]
        if not action:
            return False
        if _dispatch_evidence(action, receipt) or _failed_action(action, receipt["output"]):
            return True
        verb, arguments = action
        if verb in {"bash", "sh"} and (read := _SIMPLE_READ.fullmatch(arguments)):
            program = arguments.split()[0]
            return receipt["output"].startswith(f"{program}: {read[1]}:")
        if verb == "str_replace" and (path := _VIEW.match(arguments)) and (old := _OLD_CODE.search(arguments)):
            before = [line.strip() for line in old[1].strip().splitlines()]
            after = [line.strip() for line in arguments[old.end():].strip().splitlines()]
            return bool(after and _edit_receipt(receipt, path[1], before, after))
        if verb in {"bash", "sh"} and (test := _PYTEST_PATH.search(arguments)):
            # The session header alone does not identify which suite this receipt belongs to.
            output = receipt["output"]
            return ("test session starts" in output and bool(re.search(
                r"(?m)^" + re.escape(test[1]) + (r"[^\n]*\.py::" if test[1].endswith("/") else r"::"), output)))
        return False

    def retries_command(self, source: Excerpt, target: Excerpt) -> bool:
        position = source.position
        if (target.position != position + 1 or position == 0
                or source.field != "output" or target.field != "output" or self.records[position]["role"] != "tool"):
            return False
        before, after = self.actions[position - 1], self.actions[target.position]
        failure = _failed_action(before, source.text) if before else None
        return bool(before and after and failure and failure.kind == "command-options"
                    and _corrects_failed_action(failure, before, after, target.text))

    def reuses_tool_value(self, source: Excerpt, target: Excerpt) -> bool:
        if source.field != "output" or target.field != "output" or self.records[source.position]["role"] != "tool":
            return False
        action = self.actions[target.position]
        if action and (path := _path_reuse(self.records[source.position], self.records[target.position], action)):
            return path in source.text or path.startswith(source.text.strip().rstrip("/") + "/")
        if target.position != source.position + 1 or source.position == 0:
            return False
        reader = self.actions[source.position - 1]
        count = _LINE_COUNT.fullmatch(source.text)
        return bool(reader and reader[0] in {"bash", "sh"} and count and reader[1] == f"wc -l {count[2]}"
                    and re.search(r"\b(?:ends at|has) (?:line )?" + count[1] + r"(?: lines)?\b", target.text, re.I))

    def active_handoff(self, source: int, target: int) -> bool:
        delegation = _HANDOFF.fullmatch(self.records[source]["agent"])
        return bool(delegation and self.records[source]["role"] == self.records[target]["role"] == "agent"
                    and delegation[2].strip() == self.records[target]["agent"]
                    and not any(_HANDOFF.fullmatch(record["agent"]) for record in self.records[source + 1:target]))

    def copies_old_code(self, source: Excerpt, target: Excerpt) -> bool:
        read = self.reads.get(source.position)
        edit = self.actions[target.position]
        if not read or not edit or edit[0] != "str_replace" or source.field != "output" or target.field != "output":
            return False
        source_path, target_path = _VIEW.match(read[1]), _VIEW.match(edit[1])
        if not source_path or not target_path or source_path[1] != target_path[1]:
            return False
        if not (old := _OLD_CODE.search(edit[1])):
            return False
        overlap = (set(map(_line_text, source.text.splitlines())) & set(map(_line_text, target.text.splitlines()))
                   & set(map(_line_text, old[1].splitlines()))) - {""}
        return len(overlap) >= 2 and sum(map(len, overlap)) >= 40

    def reruns_failed_test(self, source: Excerpt, target: Excerpt) -> bool:
        if source.field != "output" or target.field != "output" or self.records[source.position]["role"] != "tool":
            return False
        failures = _FAILED_TEST.findall(source.text)
        if not failures or not re.search(r"\bpytest\s", target.text):
            return False
        output = self.records[target.position]["output"]
        return bool(_RETRY_REASON.search(output) and any(
            re.search(r"(?<![\w./-])" + re.escape(path) + r"(?=\s|::|$)", target.text) for path in failures))

    def _target_excerpts(self, position: int, edit: re.Match | None) -> list[Excerpt]:
        record = self.records[position]
        output = record["output"]
        excerpts = []
        if output:
            lines = self.lines[position]
            points = [0]
            action_line = next((i for i, line in enumerate(lines) if _ACTION_FENCE.match(line)), None)
            if action_line is not None:
                points.append(action_line)
            if edit:
                old_start = output.count("\n", 0, edit.start(1))
                new_start = output.count("\n", 0, edit.end()) + 1
                old_lines = set(map(_line_text, edit[1].splitlines()))
                changed = next((i for i in range(new_start, len(lines))
                                if (line := lines[i].strip()) and line not in old_lines and not line.startswith("\x60\x60\x60")), None)
                points.extend([old_start, changed if changed is not None else new_start])
            elif record["role"] == "tool":
                outcome = next((i for i in range(len(lines) - 1, -1, -1) if _OUTCOME.search(lines[i])), None)
                points.append(outcome if outcome is not None else max(0, len(lines) - 3))
            excerpts.extend(Excerpt(position, "output", text) for text in dict.fromkeys(
                _excerpt(lines, point) for point in points) if text)
        if request := record["input"]:
            for fragment in dict.fromkeys((request[:_EXCERPT_CHARS].strip(), request[-_EXCERPT_CHARS:].strip())):
                if fragment:
                    excerpts.append(Excerpt(position, "input", fragment))
        return excerpts

    def _best_source(self, position: int, terms: set[str], paths: set[str], old: set[str],
                     is_handoff: bool) -> Excerpt:
        def score(i: int) -> float:
            line = self.lines[position][i]
            matching_terms = self.line_terms[position][i] & terms
            return (math.fsum(self.weights.get(term, 1) for term in matching_terms)
                    + 35 * (_line_text(line) in old)
                    + 8 * bool(_paths(line) & paths)
                    + 12 * bool(is_handoff and matching_terms and _ORDER.search(line))
                    + 10 * bool(self.records[position]["role"] == "tool" and _OUTCOME.search(line))
                    + 6 * line.startswith("FAILED "))

        strongest = max(range(len(self.lines[position])), key=score)
        if strongest > 0 and _line_text(self.lines[position][strongest - 1]) in old:
            strongest -= 1
        field = "output" if self.records[position]["output"] else "input"
        return Excerpt(position, field, _excerpt(self.lines[position], strongest))

    def window(self, start: int, stop: int) -> EvidenceWindow:
        excerpts: dict[str, Excerpt] = {}
        references: dict[Excerpt, str] = {}
        sources: dict[int, set[str]] = {}
        targets: dict[int, set[str]] = {}

        def reference(excerpt: Excerpt) -> str:
            if excerpt not in references:
                name = f"E{len(references) + 1}"
                references[excerpt] = name
                excerpts[name] = excerpt
            return references[excerpt]

        rows = []
        for target in range(start, stop):
            record = self.records[target]
            output = record["output"]
            edit = _OLD_CODE.search(output)
            old_block = [line.strip() for line in edit[1].strip().splitlines()] if edit else []
            old = {line for line in old_block if len(line) >= 12}
            own = self._target_excerpts(target, edit)
            terms = _terms("\n".join(part.text for part in own))
            action = _action(record)
            paths = _paths(action[1].splitlines()[0]) if action else set()
            paths = paths or set().union(*(_paths(part.text) for part in own))
            replaced_path = _VIEW.match(action[1]) if action and action[0] == "str_replace" else None
            equivalent = self._equivalent_reads(target, replaced_path[1], old_block) if replaced_path else set()
            preferred_read = max(equivalent, key=lambda src: (self.actors[src] == record["agent"], src), default=None)
            if preferred_read is not None:
                equivalent.remove(preferred_read)
            active_handoff = next((src for src in range(target - 1, -1, -1)
                                   if "(->" in self.records[src]["agent"]), None)

            def rank(src: int) -> float:
                same_file = bool(paths & self.paths[src])
                relevance = math.fsum(self.weights.get(term, 1) for term in terms & self.terms[src])
                copied_lines = len(old & self.line_texts[src]) if same_file else 0
                same_reader = copied_lines and self.actors[src] == record["agent"]
                return relevance + 16 * same_file + 35 * copied_lines + 12 * bool(same_reader)

            earlier = [src for src in range(target) if self.lines[src] and src not in equivalent
                       and not self.independent_reads(src, target)]
            ranked = sorted(earlier, key=lambda src: (rank(src), src), reverse=True)
            selected = {src for src in ranked[:2] if rank(src) > 0}
            if preferred_read is not None:
                selected.add(preferred_read)
            if target - 1 in earlier:
                selected.add(target - 1)
            if (active_handoff in earlier and
                    self.records[active_handoff]["agent"].split("(->", 1)[1].rstrip(")").strip() == record["agent"]):
                selected.add(active_handoff)
            candidates = [self._best_source(src, terms, paths, old, src == active_handoff) for src in sorted(selected)]
            target_ids = [reference(part) for part in own]
            source_ids = [reference(part) for part in candidates if part.text]
            targets[target], sources[target] = set(target_ids), set(source_ids)
            row = f"S{record['step']}: target {', '.join(target_ids) or 'none'}; earlier {', '.join(source_ids) or 'none'}"
            if preferred_read is not None:
                old_ref = next((references[part] for part in candidates if part.text and part.position == preferred_read), None)
                if old_ref:
                    row += f"; verified OLD code source {old_ref}"
            rows.append(row)

        def render(name: str, part: Excerpt) -> str:
            record = self.records[part.position]
            caller = f" for {self.actors[part.position]}" if record["role"] == "tool" and self.actors[part.position] else ""
            return f"{name} | S{record['step']} | {record['agent']} | {record['role']}{caller} {part.field}\n{part.text}"

        table = "\n\n".join(render(name, part) for name, part in excerpts.items())
        prompt = (f"Find links into positions {start} through {stop - 1}.\n\n"
                  f"TARGETS AND ALLOWED SOURCES\n" + "\n".join(rows) + "\n\nORIGINAL EXCERPTS\n" + table)
        return EvidenceWindow(prompt, excerpts, sources, targets)
