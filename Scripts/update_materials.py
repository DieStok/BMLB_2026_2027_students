#!/usr/bin/env python3
"""BMLB 2026-2027 - get the latest course materials without losing your own work.

Run it with the launcher (it finds a Python for you):
    macOS / Linux:  bash Scripts/update_materials.sh
    Windows:        powershell -ExecutionPolicy Bypass -File Scripts\\update_materials.ps1

What it does (it never throws away anything you changed or added):
  1. Downloads the latest materials (``git fetch``).
  2. A file you changed that the teacher ALSO changed (e.g. a PDF you annotated,
     a notebook you worked in): your version is saved next to it as
     ``<name>_mine_<date>.<ext>`` and the original name gets the teacher's new
     version. Files you changed that the teacher did not touch stay as they are.
  3. Your own files (also gitignored ones) that are in the way of new teacher
     files or folders are renamed the same way (folders: ``<folder>_mine_<date>``).
  4. A course file you deleted comes back (handy: delete a file and run this
     to get a fresh copy).
  5. Before anything is changed, all your changed and new files are copied to
     ``_backup_update_materials/<timestamp>/``.
  6. Then the new materials are applied (``git merge --ff-only``). If git
     refuses, or anything goes wrong, every rename is undone and the folder is
     left as it was.

Standard library only, Python 3.8+ (it may run before the course env exists).
Inspired by nbgitpuller's merge rules (rename colliding files, restore deleted
files, back up on divergence), but here the teacher's version keeps the
original name so students always get corrections.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ENV_FILES = (
    "pyproject.toml",
    "uv.lock",
    "requirements_conda.txt",
    "course_conda_environment.yaml",
    "Scripts/setup_student_env.py",
    "Scripts/bootstrap_env.sh",
    "Scripts/bootstrap_env.ps1",
)
BACKUP_ROOT = "_backup_update_materials"
KEEP_BACKUPS = 10
MAX_BACKUP_FILE_BYTES = 200 * 1024 * 1024
MIN_GIT = (2, 18)
IS_WINDOWS = os.name == "nt"


class UpdateError(Exception):
    """A problem we explain to the student and stop on."""


def say(msg: str = "") -> None:
    print(msg, flush=True)


def _setup_console() -> None:
    # Windows consoles (cp1252) can crash on non-ASCII file names.
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]


def chunks(items: list[str], n: int = 100):
    for i in range(0, len(items), n):  # stay under the Windows command-line limit
        yield items[i : i + n]


# --------------------------------------------------------------------------- git
class Git:
    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.env = dict(os.environ)
        self.env.update(
            {
                "GIT_TERMINAL_PROMPT": "0",  # never hang on a password prompt
                "GIT_ASK_YESNO": "false",  # Git for Windows: no "Unlink failed, retry?" prompt
                "GIT_MERGE_AUTOEDIT": "no",
                "GIT_LITERAL_PATHSPECS": "1",  # file names like fig[1].png are names, not patterns
                "LC_ALL": "C",
            }
        )

    def run(
        self, *args: str, check: bool = True, capture: bool = True
    ) -> subprocess.CompletedProcess:
        cmd = ["git", "-C", str(self.repo), "-c", "core.quotepath=off", *args]
        try:
            res = subprocess.run(
                cmd,
                env=self.env,
                stdout=subprocess.PIPE if capture else None,
                stderr=subprocess.PIPE if capture else None,
            )
        except FileNotFoundError:
            raise UpdateError(
                "git is not installed (or not on PATH). See the README, step 1."
            ) from None
        if check and res.returncode != 0:
            err = (res.stderr or b"").decode("utf-8", "replace").strip() if capture else ""
            raise UpdateError(f"git {' '.join(args[:3])} ... failed:\n{err}")
        return res

    def out(self, *args: str, check: bool = True) -> str:
        return self.run(*args, check=check).stdout.decode("utf-8", "replace").strip()

    def ok(self, *args: str) -> bool:
        return self.run(*args, check=False).returncode == 0

    def z(self, *args: str) -> list[str]:
        raw = self.run(*args).stdout.decode("utf-8", "surrogateescape")
        return [p for p in raw.split("\0") if p]

    def checkout(self, commit: str, paths: list[str]) -> None:
        for part in chunks(paths):
            self.run("checkout", commit, "--", *part)


def parse_git_version(txt: str) -> tuple[int, ...]:
    """'git version 2.51.0', '... 2.45.1.windows.1', '... 2.39.5 (Apple Git-154)' -> (2, 51, 0) etc.
    Returns () if no version number is found."""
    m = re.search(r"(\d+(?:\.\d+)+)", txt)
    return tuple(int(n) for n in m.group(1).split(".")) if m else ()


def git_version(g: Git) -> tuple[int, ...]:
    return parse_git_version(g.out("--version"))


# ------------------------------------------------------------------- helpers
def parents(path: str) -> list[str]:
    parts = path.split("/")
    return ["/".join(parts[:i]) for i in range(1, len(parts))]


def pairs(entries: list[str]) -> dict[str, str]:
    """``git diff --name-status -z`` output -> {path: status letter}."""
    return {entries[i + 1]: entries[i][0] for i in range(0, len(entries) - 1, 2)}


def mine_name(path: str, date: str, taken: set[str]) -> str:
    """``a/slides.pdf`` -> ``a/slides_mine_2026-12-09.pdf`` (``_2``, ``_3``... if taken)."""
    p = Path(path)
    if p.is_dir() and not p.is_symlink():
        stem, ext = p.name, ""
    else:
        stem, ext = p.stem, p.suffix
        if not stem:  # dotfiles like ".env"
            stem, ext = p.name, ""
    n = 1
    while True:
        tag = f"_mine_{date}" + (f"_{n}" if n > 1 else "")
        cand = (p.parent / f"{stem}{tag}{ext}").as_posix()
        if cand not in taken and not os.path.lexists(cand):
            taken.add(cand)
            return cand
        n += 1


def is_locked(path: Path) -> bool:
    """Windows: is the file open in another program (Acrobat, PowerPoint, Word...)?"""
    if not IS_WINDOWS or not path.is_file() or not os.access(path, os.W_OK):
        return False
    try:
        with open(path, "r+b"):
            pass
    except PermissionError:
        return True
    except OSError:
        return False
    return False


def files_under(path: str) -> list[Path]:
    p = Path(path)
    if p.is_dir() and not p.is_symlink():
        return [Path(r) / f for r, _, fs in os.walk(p) for f in fs]
    return [p] if p.exists() else []


def remove_empty_dirs(path: str) -> None:
    if not os.path.isdir(path) or os.path.islink(path):
        return
    for root, _dirs, _files in os.walk(path, topdown=False):
        with contextlib.suppress(OSError):
            os.rmdir(root)  # only succeeds when empty


# ---------------------------------------------------------------------- plan
class Plan:
    def __init__(self) -> None:
        self.base = "HEAD"  # commit your changes are measured against
        self.old_head = ""
        self.diverged = False  # you made your own commits
        self.upstream: dict[str, str] = {}
        self.move_aside: list[tuple[str, str]] = []  # (course file, your copy's new name)
        self.moves: list[tuple[str, str]] = []  # your own files in the way: (from, to)
        self.clean_dirs: list[str] = []
        self.identical: list[tuple[str, str]] = []  # equal to the new version: (file, parked at)
        self.restore_deleted: list[str] = []
        self.keep: list[str] = []
        self.backup: list[str] = []


def same_as_base(g: Git, base: str, path: str) -> bool:
    if not os.path.isfile(path):
        return False
    return g.out("hash-object", "--", path, check=False) == g.out(
        "rev-parse", f"{base}:{path}", check=False
    )


def build_plan(g: Git, plan: Plan, upstream: str, date: str, stamp: str) -> None:
    base = plan.base
    plan.upstream = pairs(g.z("diff", "--no-renames", "-z", "--name-status", base, upstream))
    up_paths = set(plan.upstream)

    # your changes = working folder vs base (covers edits, staged files and own commits)
    local = pairs(g.z("diff", "--no-renames", "-z", "--name-status", base))
    untracked = {
        e[3:]
        for e in g.z("status", "--porcelain=v1", "-z", "-uall", "--no-renames")
        if e.startswith("?? ")
    }

    changed: set[str] = set()
    deleted: set[str] = set()
    for p, s in local.items():
        if s != "D":
            changed.add(p)
        elif not os.path.lexists(p):
            deleted.add(p)
        elif not same_as_base(g, base, p):  # e.g. 'git rm --cached', file still there
            changed.add(p)
        untracked.discard(p)

    plan.restore_deleted = sorted(deleted)
    plan.keep = sorted(changed - up_paths)

    ic = g.out("config", "--bool", "core.ignorecase", check=False) == "true"

    def key(s: str) -> str:
        return s.casefold() if ic else s

    added = {key(p) for p, s in plan.upstream.items() if s != "D"}
    added_dirs = {key(d) for p, s in plan.upstream.items() if s != "D" for d in parents(p)}
    taken: set[str] = set()
    dir_target: dict[str, str] = {}

    def in_folder_turned_file(p: str) -> str | None:
        """Where your copy of p goes if one of its folders becomes a teacher file."""
        for d in parents(p):
            if key(d) in added:
                if d not in dir_target:
                    dir_target[d] = mine_name(d, date, taken)
                    plan.clean_dirs.append(d)
                return f"{dir_target[d]}/{p[len(d) + 1 :]}"
        return None

    def identical_to_new(p: str) -> bool:
        """Raw bytes on disk == what git would write for the new version (same eol/filters)."""
        if not os.path.isfile(p) or os.path.islink(p):
            return False
        res = g.run("cat-file", "--filters", f"{upstream}:{p}", check=False)
        if res.returncode != 0:
            return False
        try:
            with open(p, "rb") as fh:
                return fh.read() == res.stdout
        except OSError:  # e.g. open in another program on Windows: check_locks reports it
            return False

    def park(p: str) -> None:  # same content as the new version: nothing to keep apart
        plan.identical.append((p, f"{BACKUP_ROOT}/{stamp}/_identical_to_new_version/{p}"))

    # 1. files you changed that the teacher also changed
    for p in sorted(changed & up_paths):
        if identical_to_new(p):
            park(p)
        else:
            plan.move_aside.append((p, in_folder_turned_file(p) or mine_name(p, date, taken)))

    # 2. your own (untracked or ignored) files in the way of new teacher paths
    aside = {p for p, _ in plan.move_aside}
    skip = (".venv/", ".git/", BACKUP_ROOT + "/")
    extras = sorted(
        e
        for e in untracked | set(g.z("ls-files", "-z", "-o", "-i", "--exclude-standard"))
        if not e.startswith(skip) and not any(d in aside for d in parents(e))
    )
    for p in extras:
        if key(p) in added or key(p) in added_dirs:  # same name, or a teacher folder goes here
            if identical_to_new(p):
                park(p)
            else:
                plan.moves.append((p, mine_name(p, date, taken)))
            continue
        target = in_folder_turned_file(p)
        if target:
            plan.moves.append((p, target))

    plan.backup = sorted(changed | untracked)


# --------------------------------------------------------------------- steps
def preflight(g: Git, repo: Path) -> None:
    if not (repo / ".git").exists():
        raise UpdateError(
            "This course folder was not downloaded with git (e.g. a ZIP download), so it cannot\n"
            "be updated automatically. Re-download the ZIP (back up your own files first) or ask\n"
            "the teacher to help you switch to a git clone."
        )
    v = git_version(g)
    if v and v < MIN_GIT:  # () = unrecognised format: don't block on it
        raise UpdateError(
            f"Your git is too old ({'.'.join(map(str, v))}); please install a newer git (README step 1)."
        )
    gitdir = Path(g.out("rev-parse", "--git-dir"))
    if not gitdir.is_absolute():
        gitdir = repo / gitdir
    for marker, what in (
        ("MERGE_HEAD", "a merge"),
        ("rebase-merge", "a rebase"),
        ("rebase-apply", "a rebase"),
        ("CHERRY_PICK_HEAD", "a cherry-pick"),
    ):
        if (gitdir / marker).exists():
            raise UpdateError(
                f"git is in the middle of {what} from an earlier command. Nothing was changed.\n"
                "Ask the teacher, or (if you know git) finish/abort it first."
            )
    unmerged = sorted(set(g.z("diff", "--name-only", "--diff-filter=U", "-z")))
    if unmerged:
        files = "\n".join(f"    {p}" for p in unmerged)
        raise UpdateError(
            "These files are still in a conflicted state from an earlier update attempt\n"
            f"(probably a 'git stash pop'):\n{files}\n"
            "Nothing was changed. Your earlier work is also still saved in 'git stash list'.\n"
            "Please show this message to the teacher."
        )


def find_upstream(g: Git) -> str:
    if not g.ok("symbolic-ref", "-q", "HEAD"):
        raise UpdateError(
            "Your course folder is not on a branch (detached HEAD). Nothing was changed.\n"
            "Ask the teacher; the fix is usually 'git checkout main'."
        )
    up = g.out("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", check=False)
    if not up or up == "@{u}":
        if g.ok("rev-parse", "--verify", "-q", "origin/main"):
            return "origin/main"
        raise UpdateError(
            "Cannot tell where the course materials come from (no upstream branch). Ask the teacher."
        )
    return up


def check_locks(plan: Plan) -> None:
    if not IS_WINDOWS:
        return
    paths = (
        [p for p, _ in plan.move_aside]
        + [p for p, _ in plan.moves]
        + list(plan.upstream)
        + plan.clean_dirs
    )
    locked = sorted({str(f) for p in paths for f in files_under(p) if is_locked(f)})
    if locked:
        files = "\n".join(f"    {p}" for p in locked)
        raise UpdateError(
            f"These files are open in another program (PowerPoint, Word, Acrobat...):\n{files}\n"
            "Close them and run the update again. Nothing was changed."
        )


def make_backup(plan: Plan, stamp: str) -> Path | None:
    root = Path(BACKUP_ROOT)
    dest, n = root / stamp, 1
    while dest.exists():  # two runs within the same second
        n += 1
        dest = root / f"{stamp}_{n}"
    for p in plan.backup:
        src = Path(p)
        if not src.is_file() or src.is_symlink():
            continue
        if src.stat().st_size > MAX_BACKUP_FILE_BYTES:
            say(f"  (not backed up, very large file: {p})")
            continue
        target = dest / p
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
    if root.is_dir():
        olds = sorted(d for d in root.iterdir() if d.is_dir())
        for d in olds[:-KEEP_BACKUPS]:
            shutil.rmtree(d, ignore_errors=True)
    return dest.resolve() if dest.exists() else None


class Journal:
    """Everything apply() did, so it can be undone if the update fails."""

    def __init__(self, g: Git) -> None:
        self.g = g
        self.steps: list[tuple] = []

    def undo(self) -> list[str]:
        problems = []
        for step in reversed(self.steps):
            try:
                kind = step[0]
                if kind == "reset":
                    self.g.run("reset", "-q", "--mixed", step[1])
                elif kind == "aside":  # (aside, course file, copy)
                    os.makedirs(os.path.dirname(step[1]) or ".", exist_ok=True)
                    os.replace(step[2], step[1])
                elif kind == "aside_dir":  # restored course file sits where your folder was
                    if os.path.lexists(step[1]) and not os.path.isdir(step[1]):
                        os.remove(step[1])
                    os.rename(step[2], step[1])
                elif kind == "move":  # (move, from, to)
                    os.makedirs(os.path.dirname(step[1]) or ".", exist_ok=True)
                    os.replace(step[2], step[1])
                elif kind == "restored":
                    for p in step[1]:
                        with contextlib.suppress(FileNotFoundError):
                            os.remove(p)
            except Exception as e:  # keep undoing the rest
                problems.append(f"{step[1]}: {e}")
        return problems


def apply_plan(g: Git, plan: Plan, branch: str, j: Journal) -> None:
    if plan.diverged:
        g.run("branch", branch, "HEAD")
        g.run("reset", "-q", "--mixed", plan.base)  # files on disk stay exactly as they are
        j.steps.append(("reset", plan.old_head))
    else:
        g.run("reset", "-q")  # unstage; files on disk are untouched
    for p, new in plan.move_aside:
        if os.path.isdir(p) and not os.path.islink(p):  # you replaced the file by a folder
            os.makedirs(os.path.dirname(new) or ".", exist_ok=True)
            os.rename(p, new)
            j.steps.append(("aside_dir", p, new))
        elif os.path.lexists(p):
            os.makedirs(os.path.dirname(new) or ".", exist_ok=True)
            shutil.copy2(p, new, follow_symlinks=False)
            j.steps.append(("aside", p, new))
        if g.ok("cat-file", "-e", f"{plan.base}:{p}"):
            g.checkout(plan.base, [p])
        elif os.path.lexists(p):
            os.remove(p)
    for src, dst in plan.identical + plan.moves:
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        os.rename(src, dst)
        j.steps.append(("move", src, dst))
    tracked_identical = [p for p, _ in plan.identical if g.ok("cat-file", "-e", f"{plan.base}:{p}")]
    if tracked_identical:
        g.checkout(plan.base, tracked_identical)
    for d in plan.clean_dirs:
        remove_empty_dirs(d)
    if plan.restore_deleted:
        g.checkout(plan.base, plan.restore_deleted)
        j.steps.append(("restored", plan.restore_deleted))


def restore_only(g: Git, dry: bool) -> None:
    """Up to date already: still bring back course files you deleted."""
    deleted = sorted(set(g.z("ls-files", "-z", "--deleted")))
    if not deleted:
        return
    say("\nThese deleted course files " + ("would be" if dry else "were") + " restored:")
    for p in deleted:
        say(f"    {p}")
    if not dry:
        g.checkout("HEAD", deleted)


def report(plan: Plan, dry: bool, backup: Path | None) -> None:
    saved = plan.move_aside + plan.moves
    if saved:
        say("\nThe teacher updated files you had changed, or added files where yours were.")
        say("YOUR version " + ("would be" if dry else "is") + " kept under a new name:")
        for orig, new in saved:
            say(f"    {orig}\n        -> {new}")
    if plan.restore_deleted:
        say("\nThese deleted course files " + ("would be" if dry else "were") + " restored:")
        for p in plan.restore_deleted:
            say(f"    {p}")
    if plan.identical:
        n = len(plan.identical)
        say(f"\n{n} file(s) you already had were identical to the new version (nothing to keep).")
    if plan.keep:
        say(f"\nYour other changes ({len(plan.keep)} file(s)) are kept as they were.")
    if plan.diverged:
        say("\nYour own git commits are kept on a branch named 'backup/my-commits-...'.")
    if backup:
        say(f"\nA safety copy of all your changed/new files is in:\n    {backup}")
    env_changed = [f for f in ENV_FILES if f in plan.upstream]
    if env_changed:
        say("\nThe Python environment files changed - re-run the setup once:")
        say("    macOS/Linux: bash Scripts/bootstrap_env.sh")
        say("    Windows:     powershell -ExecutionPolicy Bypass -File Scripts\\bootstrap_env.ps1")


# ---------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    _setup_console()
    ap = argparse.ArgumentParser(
        description="Get the latest BMLB course materials, keeping your own work."
    )
    ap.add_argument("--dry-run", action="store_true", help="only show what would happen")
    ap.add_argument("--no-fetch", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--repo", help=argparse.SUPPRESS)  # tests
    args = ap.parse_args(argv)
    dry = args.dry_run

    repo = Path(args.repo).resolve() if args.repo else Path(__file__).resolve().parent.parent
    g = Git(repo)
    now = _dt.datetime.now()
    date, stamp = now.strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d_%H%M%S")
    j = Journal(g)
    plan = Plan()
    backup = None
    start_dir = os.getcwd()

    try:
        preflight(g, repo)
        os.chdir(repo)  # all paths below are relative to the course folder
        upstream = find_upstream(g)
        say(f"Course folder: {repo}")
        if not args.no_fetch:
            say("Downloading the latest course materials ...")
            remote = upstream.split("/", 1)[0]
            if g.run("fetch", remote, capture=False, check=False).returncode != 0:
                raise UpdateError("Download failed - check your internet connection and try again.")

        head = g.out("rev-parse", "HEAD")
        up = g.out("rev-parse", upstream)
        plan.old_head = head
        if head == up:
            say("You already have the latest materials.")
            restore_only(g, dry)
            return 0
        if not g.ok("merge-base", "--is-ancestor", "HEAD", upstream):
            base = g.out("merge-base", "HEAD", upstream, check=False)
            if not base:
                raise UpdateError(
                    "Your course folder's history does not match the online version any more\n"
                    "(the course repository was rewritten). Nothing was changed. Ask the teacher."
                )
            if base == up:
                say(
                    "You have your own commits on top of the latest materials; nothing new to download."
                )
                return 0
            plan.base, plan.diverged = base, True

        build_plan(g, plan, upstream, date, stamp)
        check_locks(plan)
        if dry:
            say("\nDRY RUN - nothing was changed. This is what would happen:")
            report(plan, dry, None)
            return 0

        backup = make_backup(plan, stamp)
        try:
            apply_plan(g, plan, f"backup/my-commits-{stamp}", j)
            res = g.run("merge", "--ff-only", "--no-edit", upstream, check=False)
            if res.returncode != 0:
                raise UpdateError(
                    "git refused to apply the update:\n"
                    + res.stderr.decode("utf-8", "replace").strip()
                )
        except (UpdateError, OSError) as e:
            problems = j.undo()
            msg = f"{e}\nAll renames were undone; your files are as they were."
            if problems:
                msg = f"{e}\nSome steps could not be undone:\n    " + "\n    ".join(problems)
            if backup:
                msg += f"\nA safety copy of all your changed/new files is in {backup}"
            raise UpdateError(msg + "\nPlease show this message to the teacher.") from None

        say("\nUpdated to the latest course materials.")
        report(plan, dry, backup)
        return 0
    except UpdateError as e:
        say(f"\nUPDATE STOPPED: {e}")
        return 1
    except OSError as e:
        say(f"\nUPDATE STOPPED (unexpected file problem, nothing was changed yet): {e}")
        if backup:
            say(f"A safety copy of all your changed/new files is in {backup}")
        return 1
    finally:
        os.chdir(start_dir)


if __name__ == "__main__":
    sys.exit(main())
