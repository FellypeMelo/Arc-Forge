from __future__ import annotations

import io
import os
import shutil
import subprocess

import git


def _resolve_git_executable() -> str:
    """
    Resolve GIT_PYTHON_GIT_EXECUTABLE to an absolute path once, at import time
    (i.e. with the process's own cwd, never an attacker-controlled one).

    The calls below pass `cwd=self._working_dir` (an installed extension's
    directory) straight to subprocess.check_output. If the executable name is
    left unqualified (the GitPython default, "git"), Windows' CreateProcess
    search order checks that `cwd` *before* PATH -- so a malicious repo that
    ships its own "git.exe" at its root would run instead of the real Git
    (CVE-2023-40590). Passing an absolute path instead skips that search
    entirely, closing the hijack regardless of the installed GitPython
    version (GitPython's own CVE-2023-40590/CVE-2024-22190 fixes don't cover
    this class's raw subprocess calls, since it deliberately bypasses
    GitPython's own Git.execute() to avoid persistent processes).
    """
    configured = git.Git.GIT_PYTHON_GIT_EXECUTABLE
    if os.path.dirname(configured):
        # Already a path (absolute, or a caller-configured relative path) --
        # not subject to unqualified-name search, use as-is.
        return configured
    return shutil.which(configured) or configured


_RESOLVED_GIT_EXECUTABLE = _resolve_git_executable()


class Git(git.Git):
    """
    Git subclassed to never use persistent processes.
    """

    def _get_persistent_cmd(self, attr_name, cmd_name, *args, **kwargs):
        raise NotImplementedError(f"Refusing to use persistent process: {attr_name} ({cmd_name} {args} {kwargs})")

    def get_object_header(self, ref: str | bytes) -> tuple[str, str, int]:
        ret = subprocess.check_output(
            [_RESOLVED_GIT_EXECUTABLE, "cat-file", "--batch-check"],
            input=self._prepare_ref(ref),
            cwd=self._working_dir,
            timeout=2,
        )
        return self._parse_object_header(ret)

    def stream_object_data(self, ref: str) -> tuple[str, str, int, Git.CatFileContentStream]:
        # Not really streaming, per se; this buffers the entire object in memory.
        # Shouldn't be a problem for our use case, since we're only using this for
        # object headers (commit objects).
        ret = subprocess.check_output(
            [_RESOLVED_GIT_EXECUTABLE, "cat-file", "--batch"],
            input=self._prepare_ref(ref),
            cwd=self._working_dir,
            timeout=30,
        )
        bio = io.BytesIO(ret)
        hexsha, typename, size = self._parse_object_header(bio.readline())
        return (hexsha, typename, size, self.CatFileContentStream(size, bio))


class Repo(git.Repo):
    GitCommandWrapperType = Git
