"""Run the RISE bash tool with a read-only candidate view and no network."""
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .ranked_rg import prepare_loop
from .rise.tools import make_bash_tool


class Sandbox:
    def __init__(self, views, scratch, rg):
        self.views = views
        self.scratch = scratch.resolve()
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.rg = rg
        self.bwrap = shutil.which("bwrap")
        if self.bwrap is None:
            raise RuntimeError("bubblewrap (bwrap) is required for sandboxed bash")

    def _command(self, view, cwd, shell_code):
        shell_code = prepare_loop(shell_code)
        helper = Path(__file__).with_name("ranked_rg.py").resolve()
        args = [self.bwrap, "--die-with-parent", "--unshare-all", "--clearenv",
                "--ro-bind", "/usr", "/usr"]
        for name in ("/bin", "/sbin", "/lib", "/lib64"):
            path = Path(name)
            if path.is_symlink():
                args.extend(("--symlink", str(path.readlink()), name))
            elif path.exists():
                args.extend(("--ro-bind", name, name))
        args.extend(("--proc", "/proc", "--dev", "/dev", "--dir", "/etc"))
        if Path("/etc/ld.so.cache").exists():
            args.extend(("--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache"))
        args.extend(("--bind", str(self.scratch), "/tmp",
                     "--ro-bind", str(view), str(view), "--dir", "/tool-bin",
                     "--ro-bind", str(helper), "/tool-bin/rg",
                     "--ro-bind", str(helper), "/tool-bin/rise-ranked-loop",
                     "--ro-bind", str(self.rg), "/tool-bin/rg-real",
                     "--ro-bind", str(self.views.rank_file), "/tool-bin/ranks.json",
                     "--setenv", "RISE_RG_REAL", "/tool-bin/rg-real",
                     "--setenv", "RISE_RANK_FILE", "/tool-bin/ranks.json",
                     "--setenv", "RISE_RANK_WORKSPACE", str(self.views.workspace),
                     "--setenv", "PATH", "/tool-bin:/usr/bin:/bin",
                     "--setenv", "HOME", "/tmp",
                     "--setenv", "TMPDIR", "/tmp",
                     "--setenv", "LANG", "C.UTF-8",
                     "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
                     "--chdir", str(cwd), "--", "/bin/bash", "-c", shell_code))
        return args

    def execute(self, args):
        try:
            view, cwd = self.views.resolve_cwd(args.get("cwd"))
        except ValueError as exc:
            return f"Error: {exc}"

        def launch(argv, **options):
            options.pop("cwd", None)
            return subprocess.Popen(self._command(view, cwd, argv[2]), **options)

        return make_bash_tool(cwd, popen=launch, hard_timeout_seconds=180)(args)


def check_sandbox(rg):
    from types import SimpleNamespace
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Answering requires Linux with bubblewrap")
    if not Path("/usr/bin/python3").is_file():
        raise RuntimeError("Sandboxed rg requires /usr/bin/python3")
    with TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        workspace = root / "work"
        view = workspace / "q001"
        view.mkdir(parents=True)
        (view / "sample.txt").write_text("rise_sandbox_check\n", encoding="utf-8")
        ranks = root / "rank.json"
        ranks.write_text('{"best_rank":{}}', encoding="utf-8")
        views = SimpleNamespace(workspace=workspace, rank_file=ranks,
                                resolve_cwd=lambda _: (view, view))
        result = Sandbox(views, root / "scratch", rg).execute(
            {"cwd": "q001", "command": "rg -n rise_sandbox_check sample.txt"})
        if result != "1:rise_sandbox_check":
            raise RuntimeError(f"Sandbox preflight failed: {result}")
