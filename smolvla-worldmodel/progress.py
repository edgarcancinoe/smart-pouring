"""A training run at a glance, read from its log: one line per finished round, then one live line with the stage, the
round, the pours and the time left. It only reads the log, so it can be opened and closed while a run goes on.

  round 11  watered  67%  rightward  83%  far_left  17%  rest  83%  · 8m
  [TRAIN > test]  round 12 (last: 19) [#############-------] 63%  · pours 14/24, 10 watered · ~56m left

Failures (a pour that crashed, out of memory, a failed upload) and the test's final table are printed as they come.

Usage: ./run progress                   follows the newest log in results/logs/, in a second terminal
       ./run progress <file>            that log
       ... 2>&1 | tee <log> | ./run progress    in the run's own terminal, instead of the full output
"""
import ast
import os
import re
import shutil
import sys
import time
from pathlib import Path

LOGS = Path(__file__).parent / "results" / "logs"
ROUNDS = int(os.environ.get("RLT_ROUNDS", 20))  # when the log doesn't say ("=== training: N rounds", printed by ./run rltoken)
BAR = 20                # characters
TROUBLE = re.compile(r"FAILED:|OutOfMemory|out of memory|^Traceback|upload to the Hub failed|^AssertionError")


def seconds(clock):
    """"1h02m03s" / "8m12s" -> s"""
    return sum(int(n) * dict(h=3600, m=60, s=1)[u] for n, u in re.findall(r"(\d+)([hms])", clock))


def short(s):
    return f"{int(s) // 3600}h{int(s) % 3600 // 60:02d}m" if s >= 3600 else f"{max(int(s) // 60, 1)}m"


class Progress:
    def __init__(self):
        self.rounds, self.round = ROUNDS, 0  # rounds in all, the running one (or the next)
        self.total = self.done = self.watered = self.lifted = 0  # the running round's (or the test's) pours
        self.took, self.left, self.times = 0, "", []  # this batch's elapsed s and time left, the rounds' durations
        self.table = False

    def test(self):
        """shortcut: told apart by size, a training round has 24 pours or fewer and every test 60 or more"""
        return self.round >= self.rounds or self.total > 48

    def read(self, line):
        """One log line -> a line to keep on screen, or None."""
        line = line.rstrip()
        if m := re.match(r"=== training: (\d+) rounds", line):
            self.rounds, self.round, self.times = int(m[1]), 0, []
        elif m := re.match(r"=== RL token round (\d+): (\{.*\})", line):
            row = ast.literal_eval(re.sub(r"\bnan\b", "None", m[2]))
            self.round = int(m[1]) + 1
            self.times.append(self.took + row.get("update_s", 0))
            keep = [(k.replace("watered_", ""), v) for k, v in row.items() if v is not None and re.match(r"watered|held_|handover", k)]
            self.total = self.done = 0
            return f"round {m[1]:>2}  " + "  ".join(f"{k} {v:4.0%}" for k, v in keep) + f"  · {short(self.times[-1])}"
        elif m := re.match(r"=== .*: (\d+) of \d+ units to run", line):
            self.total, self.done, self.watered, self.lifted, self.took, self.left = int(m[1]), 0, 0, 0, 0, ""
        elif m := re.match(r"\[ *(\d+)/(\d+)\] \S*?-(\d+) .* · (\w+) elapsed(?:, ~(\w+) left)?", line):
            self.done, self.total, self.took, self.left = int(m[1]), int(m[2]), seconds(m[4]), m[5] or ""
            if not self.test():
                self.round = int(m[3]) // 100  # training units are <plant>-0-<100 x round + i>: right for a resumed run too
        elif " · watered " in line and " · ended: " in line:
            self.watered += "watered yes" in line
            self.lifted += "lifted yes" in line
        elif TROUBLE.search(line):
            return "!! " + line.strip()
        elif re.match(r"run +grasps +arm +plain", line):
            self.table = True
        elif line.startswith("arm/plain:"):
            self.table = False
        return line if self.table else None

    def status(self):
        if self.test():
            frac, what = self.done / max(self.total, 1), "test"
            left = f"~{short(seconds(self.left))} left" if self.left else "done" if self.total and self.done >= self.total else "starting"
        else:
            frac, what = (self.round + self.done / max(self.total, 1)) / self.rounds, f"round {self.round} (last: {self.rounds - 1})"  # numbered as in W&B
            per = sum(self.times) / len(self.times) if self.times else (self.took + seconds(self.left)) if self.left else 0
            left = f"~{short(per * self.rounds * (1 - frac))} left" if per else "starting"
        n = round(BAR * frac)
        stages = "[train > TEST]" if self.test() else "[TRAIN > test]"
        got = f"{self.watered} watered" if self.watered or not self.lifted else f"{self.lifted} lifted"
        return f"{stages}  {what} [{'#' * n}{'-' * (BAR - n)}] {frac:.0%}  · pours {self.done}/{self.total}, {got} · {left}"


def lines():
    """The piped log's lines, or a file's (then it waits for more: None)."""
    if len(sys.argv) < 2 and not sys.stdin.isatty():
        yield from iter(sys.stdin.readline, "")
        return
    logs = sorted(LOGS.glob("*.log"), key=os.path.getmtime)
    path = sys.argv[1] if len(sys.argv) > 1 else logs[-1] if logs else sys.exit(f"no log in {LOGS}")
    print(f"{path}  (Ctrl-C closes this view, not the run)")
    part = ""
    with open(path, errors="replace") as f:
        while True:
            part += (new := f.readline())
            if part.endswith("\n"):
                yield part
                part = ""
            elif not new:
                yield None
                time.sleep(1)


def main():
    p, piped = Progress(), len(sys.argv) < 2 and not sys.stdin.isatty()
    for line in lines():
        keep = p.read(line) if line is not None else None
        if keep is not None:
            print(f"\r\033[K{keep}", flush=True)
        if line is None or piped:
            print(f"\r\033[K{p.status()[:shutil.get_terminal_size().columns - 1]}", end="", flush=True)
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
