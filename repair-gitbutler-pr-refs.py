#!/usr/bin/env python3
"""Repair stale GitButler PR references for an old repository/fork.

This script is intentionally conservative:
  - It scans GitButler's local TOML + SQLite state for forge review rows whose
    repo URLs mention a user-provided repo prefix (for example
    "foxfirecodes/pi-auto").
  - It prints a plan and requires confirmation before writing.
  - It backs up every touched file before applying changes.

Typical use, from inside a repository:

    ~/code/gitbutler-scripts/repair-gitbutler-pr-refs.py foxfirecodes/pi-auto

What it can repair:
  - Delete stale `forge_reviews` rows for old fork PRs.
  - Clear `pr_number` references to those stale PRs from virtual branch heads.
  - Drop inactive stacks whose heads only point at stale PRs.
  - If GitButler's default target URL still points at the stale repo prefix,
    replace it with `git remote get-url origin`.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ForgeReview:
    number: int
    html_url: str
    source_branch: str
    target_branch: str
    sha: str
    repository_ssh_url: str | None
    repository_https_url: str | None
    repo_owner: str | None
    closed_at: str | None


@dataclass(frozen=True)
class StackHead:
    stack_id: str
    position: int
    name: str
    head_sha: str
    pr_number: int | None
    archived: int


def run(cmd: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(
        cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if proc.returncode != 0:
        raise SystemExit(f"Command failed: {' '.join(cmd)}\n{proc.stderr.strip()}")
    return proc.stdout.strip()


def resolve_repo_root(start: Path) -> Path:
    return Path(run(["git", "rev-parse", "--show-toplevel"], cwd=start)).resolve()


def resolve_git_dir(repo: Path) -> Path:
    out = run(["git", "rev-parse", "--path-format=absolute", "--git-dir"], cwd=repo)
    return Path(out).resolve()


def current_origin_url(repo: Path) -> str | None:
    proc = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=repo,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def norm(s: object) -> str:
    return str(s or "").lower()


def review_matches(review: ForgeReview, repo_prefix: str) -> bool:
    needle = (
        repo_prefix.lower()
        .strip()
        .removeprefix("https://github.com/")
        .removesuffix(".git")
    )
    fields = [
        review.html_url,
        review.repository_ssh_url,
        review.repository_https_url,
        review.repo_owner,
    ]
    return any(needle in norm(field) for field in fields)


def load_reviews(db: Path) -> list[ForgeReview]:
    with sqlite3.connect(db) as con:
        rows = con.execute(
            """
            SELECT number, html_url, source_branch, target_branch, sha,
                   repository_ssh_url, repository_https_url, repo_owner, closed_at
            FROM forge_reviews
            ORDER BY number
            """
        ).fetchall()
    return [ForgeReview(*row) for row in rows]


def load_stack_heads(db: Path) -> list[StackHead]:
    with sqlite3.connect(db) as con:
        rows = con.execute(
            """
            SELECT stack_id, position, name, head_sha, pr_number, archived
            FROM vb_stack_heads
            ORDER BY stack_id, position
            """
        ).fetchall()
    return [StackHead(*row) for row in rows]


def load_stack_workspace_flags(db: Path) -> dict[str, bool]:
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT id, in_workspace FROM vb_stacks").fetchall()
    return {str(stack_id): bool(in_workspace) for stack_id, in_workspace in rows}


def stacks_to_drop(
    heads: list[StackHead], in_workspace: dict[str, bool], stale_prs: set[int]
) -> set[str]:
    by_stack: dict[str, list[StackHead]] = {}
    for head in heads:
        by_stack.setdefault(head.stack_id, []).append(head)

    drop: set[str] = set()
    for stack_id, stack_heads in by_stack.items():
        if in_workspace.get(stack_id, False):
            continue
        pr_numbers = [h.pr_number for h in stack_heads if h.pr_number is not None]
        if pr_numbers and all(pr in stale_prs for pr in pr_numbers):
            drop.add(stack_id)
    return drop


def remove_toml_stack_block(text: str, stack_id: str) -> tuple[str, bool]:
    marker = f"\n[branches.{stack_id}]"
    start = text.find(marker)
    if start < 0:
        # Also handle stack at very beginning of file.
        marker = f"[branches.{stack_id}]"
        start = text.find(marker)
        if start != 0:
            return text, False
    next_match = re.search(r"\n\[branches\.[^\]]+\]", text[start + 1 :])
    if next_match:
        end = start + 1 + next_match.start()
    else:
        end = len(text)
    new_text = text[:start].rstrip() + "\n\n" + text[end:].lstrip()
    return new_text, True


def update_toml(
    text: str,
    stale_prs: set[int],
    drop_stack_ids: set[str],
    old_prefix: str,
    origin_url: str | None,
) -> tuple[str, list[str]]:
    changes: list[str] = []
    out = text

    for stack_id in sorted(drop_stack_ids):
        out, removed = remove_toml_stack_block(out, stack_id)
        if removed:
            changes.append(f"remove inactive TOML stack {stack_id}")

    # Clear stale pr_number lines that remain outside dropped stacks.
    def pr_repl(match: re.Match[str]) -> str:
        pr = int(match.group(1))
        if pr in stale_prs:
            changes.append(f"remove TOML pr_number = {pr}")
            return ""
        return match.group(0)

    out = re.sub(r"^pr_number\s*=\s*(\d+)\n", pr_repl, out, flags=re.MULTILINE)

    if origin_url:
        needle = (
            old_prefix.lower()
            .strip()
            .removeprefix("https://github.com/")
            .removesuffix(".git")
        )
        lines = out.splitlines(keepends=True)
        in_default_target = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                in_default_target = stripped == "[default_target]"
            if (
                in_default_target
                and stripped.startswith("remoteUrl")
                and needle in stripped.lower()
            ):
                lines[i] = f'remoteUrl = "{origin_url}"\n'
                changes.append(f"update TOML default_target.remoteUrl -> {origin_url}")
        out = "".join(lines)

    return out, changes


def backup_files(paths: Iterable[Path], backup_root: Path) -> None:
    backup_root.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.exists():
            shutil.copy2(path, backup_root / path.name)


def print_plan(
    repo: Path,
    gb_dir: Path,
    stale_reviews: list[ForgeReview],
    stale_prs: set[int],
    drop_stack_ids: set[str],
    origin_url: str | None,
    toml_changes: list[str],
) -> None:
    print(f"Repository: {repo}")
    print(f"GitButler dir: {gb_dir}")
    print()
    if stale_reviews:
        print("Stale forge_reviews to delete:")
        for r in stale_reviews:
            print(
                f"  - #{r.number}: {r.html_url} ({r.source_branch} -> {r.target_branch}) repo={r.repository_https_url or r.repository_ssh_url}"
            )
    else:
        print("No matching stale forge_reviews found.")
    print()
    if stale_prs:
        print(
            "PR numbers treated as stale:", ", ".join(str(n) for n in sorted(stale_prs))
        )
        print(
            "SQLite vb_stack_heads with those PR numbers will be set to NULL unless their entire inactive stack is dropped."
        )
    if drop_stack_ids:
        print("Inactive stacks to delete because all PR refs are stale:")
        for sid in sorted(drop_stack_ids):
            print(f"  - {sid}")
    if origin_url:
        print(f"Current git origin URL for default-target repair: {origin_url}")
    if toml_changes:
        print("TOML changes:")
        for change in toml_changes:
            print(f"  - {change}")
    print()


def apply_sqlite(
    db: Path,
    stale_prs: set[int],
    drop_stack_ids: set[str],
    old_prefix: str,
    origin_url: str | None,
) -> None:
    with sqlite3.connect(db) as con:
        con.execute("BEGIN")
        try:
            if stale_prs:
                placeholders = ",".join("?" for _ in stale_prs)
                con.execute(
                    f"DELETE FROM forge_reviews WHERE number IN ({placeholders})",
                    tuple(sorted(stale_prs)),
                )
                if drop_stack_ids:
                    stack_placeholders = ",".join("?" for _ in drop_stack_ids)
                    con.execute(
                        f"DELETE FROM vb_stack_heads WHERE stack_id IN ({stack_placeholders})",
                        tuple(sorted(drop_stack_ids)),
                    )
                    con.execute(
                        f"DELETE FROM vb_branch_targets WHERE stack_id IN ({stack_placeholders})",
                        tuple(sorted(drop_stack_ids)),
                    )
                    con.execute(
                        f"DELETE FROM hunk_assignments WHERE stack_id IN ({stack_placeholders})",
                        tuple(sorted(drop_stack_ids)),
                    )
                    con.execute(
                        f"DELETE FROM vb_stacks WHERE id IN ({stack_placeholders})",
                        tuple(sorted(drop_stack_ids)),
                    )
                con.execute(
                    f"UPDATE vb_stack_heads SET pr_number = NULL WHERE pr_number IN ({placeholders})",
                    tuple(sorted(stale_prs)),
                )
            if origin_url:
                needle = (
                    old_prefix.lower()
                    .strip()
                    .removeprefix("https://github.com/")
                    .removesuffix(".git")
                )
                for table, cols in {
                    "vb_state": ["default_target_remote_url"],
                    "vb_branch_targets": ["remote_url", "push_remote_name"],
                }.items():
                    for col in cols:
                        try:
                            rows = con.execute(
                                f"SELECT rowid, {col} FROM {table}"
                            ).fetchall()
                        except sqlite3.OperationalError:
                            continue
                        for rowid, value in rows:
                            if value and needle in str(value).lower():
                                con.execute(
                                    f"UPDATE {table} SET {col} = ? WHERE rowid = ?",
                                    (origin_url, rowid),
                                )
            con.commit()
        except Exception:
            con.rollback()
            raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repair stale GitButler PR refs for an old repo/fork prefix."
    )
    parser.add_argument(
        "repo_prefix", help="Old repo prefix to remove, e.g. foxfirecodes/pi-auto"
    )
    parser.add_argument(
        "--repo", type=Path, default=Path.cwd(), help="Repository path (default: cwd)"
    )
    parser.add_argument(
        "--yes", action="store_true", help="Apply without interactive confirmation"
    )
    parser.add_argument(
        "--no-drop-stacks",
        action="store_true",
        help="Do not delete inactive stacks whose PR refs are all stale; only clear PR numbers",
    )
    args = parser.parse_args()

    repo = resolve_repo_root(args.repo.resolve())
    git_dir = resolve_git_dir(repo)
    gb_dir = git_dir / "gitbutler"
    toml_path = gb_dir / "virtual_branches.toml"
    db_path = gb_dir / "but.sqlite"
    if not toml_path.exists() or not db_path.exists():
        raise SystemExit(f"Could not find GitButler state at {gb_dir}")

    reviews = load_reviews(db_path)
    stale_reviews = [r for r in reviews if review_matches(r, args.repo_prefix)]
    stale_prs = {r.number for r in stale_reviews}
    heads = load_stack_heads(db_path)
    in_workspace = load_stack_workspace_flags(db_path)
    drop_ids = (
        set() if args.no_drop_stacks else stacks_to_drop(heads, in_workspace, stale_prs)
    )
    origin_url = current_origin_url(repo)

    original_toml = toml_path.read_text()
    new_toml, toml_changes = update_toml(
        original_toml, stale_prs, drop_ids, args.repo_prefix, origin_url
    )

    print_plan(
        repo, gb_dir, stale_reviews, stale_prs, drop_ids, origin_url, toml_changes
    )
    if not stale_reviews and not toml_changes and not drop_ids:
        print("Nothing to do.")
        return 0

    if not args.yes:
        answer = input("Apply these GitButler state changes? Type 'yes' to continue: ")
        if answer.strip().lower() != "yes":
            print("Aborted; no changes written.")
            return 1

    timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_root = Path("/tmp") / f"gitbutler-pr-ref-repair-{timestamp}"
    backup_files(
        [
            toml_path,
            db_path,
            gb_dir / "edit_mode_metadata.toml",
            gb_dir / "operations-log.toml",
        ],
        backup_root,
    )
    print(f"Backed up state to {backup_root}")

    toml_path.write_text(new_toml)
    apply_sqlite(db_path, stale_prs, drop_ids, args.repo_prefix, origin_url)
    print("Applied changes.")
    print("Run `but status -fv` and refresh the GitButler GUI to verify.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
