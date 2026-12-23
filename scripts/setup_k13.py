"""BRIEF §13: image-policy repair jobs (sim cell on the server). One job per policy family; the agent gets the base
policy's logs up to its 3rd failure (dev episodes 0..k), the 20 training demonstrations with camera frames, and a
robot budget for confirmation only.
usage: python scripts/setup_k13.py --kind ode|act [--episodes 20 --batches 2 --usd 20]"""
import argparse, json, pathlib, sys
KIT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIT))

INTRO = """# Repair task: a robot policy fails too often in its cell

You are a weight-space engineer. A robot policy learned by imitation (camera images + robot state -> joint targets)
fails in a sizeable fraction of episodes in the cell it was trained for. **Your job: find out why from the few logged
failures, the training data and the network itself, then repair the policy by editing its weights so that more
episodes succeed, confirming with a few real rollouts.** Nobody tells you the cause. Follow the recipe below.
The line deliberately gave you very little data (a handful of logged episodes): working from little data is the point."""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kind", required=True); ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--batches", type=int, default=2); ap.add_argument("--usd", type=float, default=20.0)
    ap.add_argument("--ext", action="store_true", help="allow declarative architecture extensions (image ODE)")
    a = ap.parse_args()
    from wsp_kit.core.adapter import get_adapter
    from wsp_kit.core.episode import load_logs
    from wsp_kit.runner.workspace import create_job, JOBS
    R = KIT / "runs" / "k13"
    _, lay = load_logs([R / f"initial_{a.kind}"])
    ad = get_adapter(f"img_{a.kind}"); sd, meta = ad.import_checkpoint(R / "ckpt" / f"{a.kind}_final.pt", layout=lay)
    meta["allow_ext"] = bool(a.ext)
    n0 = len(load_logs([R / f"initial_{a.kind}"])[0])
    jid, ws = create_job(sd, meta, R / "train_r1_n20", [R / f"initial_{a.kind}"], KIT / "testbed" / "pih_img" / "task.md",
                         budget_episodes=a.episodes, budget_batches=a.batches, usd=a.usd, kb_mode="full", intro=INTRO,
                         note=f"BRIEF §13 image {a.kind} repair{' (extensions allowed)' if a.ext else ''}; initial = dev 0..{n0 - 1} (base, up to the 3rd failure)")
    (JOBS / jid / "operator_cursor.json").write_text(json.dumps({"next": n0}))
    print(jid, ws)


if __name__ == "__main__":
    main()
