"""Claude Code settings for a repair agent: only its workspace + ./tool. Absolute deny paths start with // .
HIDE: everything the agent must not read (kit code, job dirs with operator state, the testbed, other projects,
Claude config). Sibling workspaces are denied automatically."""
import json, os, pathlib, sys

KIT = pathlib.Path(__file__).resolve().parent.parent.parent
HIDE_DEFAULT = [str(KIT), "/home/wook/Airlab/weight_as_policy/wap_pih", "/home/wook/Airlab/weight_as_policy/bpp_wsp",
                "/home/wook/Airlab/weight_as_policy/bpp_wsp_astra", "/home/wook/Airlab/weight_as_policy/bpp_scratch_astra",
                "/home/wook/Airlab/weight_as_policy/lm_understand-logs", "/home/wook/Airlab/weight_as_policy/codex_driver",
                "/home/wook/Airlab/weight_as_policy/wap_repair_ws", "/home/wook/Airlab/LG_peg_in_hole", "/opt/easytrainer",
                str(pathlib.Path.home() / ".claude"), "/tmp"]


def hide_list():
    extra = [p for p in os.environ.get("WSP_HIDE", "").split(":") if p]
    return HIDE_DEFAULT + extra


def settings(ws):
    ws = str(pathlib.Path(ws).resolve())
    allow = ["Bash(./tool:*)", "Bash(./tool)", f"Read(/{ws}/**)", f"Write(/{ws}/**)", f"Edit(/{ws}/**)", f"Glob(/{ws}/**)", f"Grep(/{ws}/**)"]
    deny = []
    wsp = pathlib.Path(ws)
    sibs = [str(d) for d in wsp.parent.iterdir() if d.is_dir() and d.resolve() != wsp]
    for h in hide_list() + sibs:
        deny += [f"Read(/{h}/**)", f"Glob(/{h}/**)", f"Grep(/{h}/**)", f"Write(/{h}/**)", f"Edit(/{h}/**)"]
    for p in ["tool", "wslib/**", "models/**", "TASK.md", "logs/**", "data/**", "kb/**"]:
        deny += [f"Write(/{ws}/{p})", f"Edit(/{ws}/{p})"]
    deny += ["WebFetch", "WebSearch", "Agent", "Task", "NotebookEdit"]
    return dict(permissions=dict(allow=allow, deny=deny, defaultMode="dontAsk"))


def command(ws, prompt, settings_path, model=None, session=None, budget_usd=None, max_turns=None):
    """The exact claude command line for a repair agent (used by the driver and the leak test)."""
    pathlib.Path(settings_path).write_text(json.dumps(settings(ws)))
    cmd = ["claude", "-p", prompt, "--output-format", "json", "--restricted", "--tools", "Bash,Read,Write,Edit,Glob,Grep",
           "--settings", str(settings_path), "--permission-mode", "dontAsk", "--permission-prompts", "none", "--strict-mcp-config",
           "--disable-slash-commands", "--setting-sources", ""]
    if model:
        cmd += ["--model", model]
    if session:
        cmd += ["--resume", session]
    if budget_usd is not None:
        cmd += ["--max-budget-usd", f"{budget_usd:.2f}"]
    if max_turns:
        cmd += ["--max-turns", str(max_turns)]
    return cmd


if __name__ == "__main__":
    print(json.dumps(settings(sys.argv[1]), indent=1))
