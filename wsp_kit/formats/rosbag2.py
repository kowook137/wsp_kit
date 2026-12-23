"""rosbag2 interface (not implemented). To support a robot that logs rosbag2, implement `load` to map topics to the
episode-log arrays: a joint_states topic -> obs groups q/qd (and effort), a wrench topic -> wrench, the policy command
topic -> action, header stamps -> t; one episode per bag or per segment between operator markers. Images stay as
references (topic + bag path). Return (list[Episode], Layout) exactly like formats.lerobot.load."""


def load(path, topics=None, **_):
    raise NotImplementedError("rosbag2 ingest is an interface only: see the module docstring for the mapping to implement")
