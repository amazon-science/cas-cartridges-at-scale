# Adapted from g4kmu-paper (https://github.com/uhh-hcds/g4kmu-paper),
# src/g4k/datasets/finqa/finqa_parser.py, Copyright (c) 2026 Jan Strich,
# licensed under the MIT License (see THIRD-PARTY-LICENSES).
# Modified by Amazon.com, Inc. or its affiliates.
# SPDX-License-Identifier: MIT
"""Evaluate a FinQA formula answer (e.g. `divide(subtract(678.30, 925.43), 925.43)`) against a table."""

from typing import Any, Callable


class FinQAParser:
    ops = [
        ("add",      lambda x, y: x + y),
        ("subtract", lambda x, y: x - y),
        ("multiply", lambda x, y: x * y),
        ("divide",   lambda x, y: x / y),
        ("exp",      lambda x, y: x ** y),
        ("greater",  lambda x, y: x > y),
    ]
    t_ops: list[tuple[str, Callable[[Any], Any]]] = [
        ("table_sum",     sum),
        ("table_average", lambda x: sum(x) / len(x)),
        ("table_max",     max),
        ("table_min",     min),
    ]

    def __init__(self, table: str) -> None:
        self.table_list = self._parse_table(table)

    @staticmethod
    def _parse_table(table: str) -> list[list[str]]:
        return [[x.strip() for x in row.split("|")[2:-1]] for row in table.splitlines()[2:]]

    @staticmethod
    def _parse_entry(entry: str) -> float | None:
        if not entry:
            return None
        if entry.startswith("$"):
            entry = entry[2:]
        if not entry:
            return None
        if "(" in entry:
            entry = entry.split("(")[0].strip()
        try:
            return float(entry.replace("%", "e-2"))
        except ValueError:
            return None

    def _read_table(self, row_name: str) -> list[float]:
        for row in self.table_list:
            if row[0] != row_name:
                continue
            res = [self._parse_entry(x) for x in row[1:]]
            if any(x is None for x in res):
                raise ValueError(f"non-numeric entry in row '{row_name}'")
            return res  # type: ignore
        raise ValueError(f"row '{row_name}' not found")

    def parse(self, program: str) -> str:
        self._prog = program
        ans, end = self._parse_prog(0)
        if end != len(self._prog):
            raise ValueError("extra string at end")
        ans_str = ("yes" if ans else "no") if isinstance(ans, bool) else str(ans)
        return ans_str

    def _parse_prog(self, beg: int) -> tuple[float | bool, int]:
        prog = self._prog
        for op, func in self.ops:
            token = op + "("
            if not prog.startswith(token, beg):
                continue
            beg += len(token)
            n1, beg = self._parse_prog(beg)
            if not prog.startswith(", ", beg):
                raise ValueError("missing ','")
            n2, beg = self._parse_prog(beg + 2)
            if not prog.startswith(")", beg):
                raise ValueError("missing ')'")
            return func(float(n1), float(n2)), beg + 1

        for t_op, t_func in self.t_ops:
            token = t_op + "("
            if not prog.startswith(token, beg):
                continue
            beg += len(token)
            ind = prog.find(",", beg)
            name, beg = prog[beg:ind], ind
            if not prog.startswith(", none)", beg):
                raise ValueError("missing 'none'")
            return t_func(self._read_table(name)), beg + 7

        if prog.startswith("const_", beg):
            beg += 6
        end = beg
        while end < len(prog) and prog[end] not in (",", ")"):
            end += 1
        return float(prog[beg:end].replace("%", "e-2").replace("m", "-")), end
