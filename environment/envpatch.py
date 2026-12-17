"""Pure helpers for the P1.7 new-environment container patch.

The patch touches solve containers only: the agent's `bash -c` tool shells get
the testbed interpreter via BASH_ENV, and a read-only offline wheelhouse is
mounted at /wheelhouse with pip pointed at it. Official evaluation containers
are not modified.
"""

SOLVE_ENV = {
    "BASH_ENV": "/opt/testbed-env.sh",
    "PIP_NO_INDEX": "1",
    "PIP_FIND_LINKS": "file:///wheelhouse",
    "PIP_ONLY_BINARY": ":all:",
    "PIP_DISABLE_PIP_VERSION_CHECK": "1",
    "PIP_NO_CACHE_DIR": "1",
}

EVAL_MODULE = "swebench.harness.run_evaluation"
EVAL_CALLER = ("swerouter.harness.container_runner", "run_upstream_eval")


def instance_from_name(name):
    """Return the instance id from a SWE-bench container name, else None.

    swebench.harness.test_spec.TestSpec.get_instance_container_name builds
    ``sweb.eval.<instance_id>.<run_id>`` (docker may prefix a leading slash).
    """
    if not name:
        return None
    parts = str(name).strip("/").split(".")
    if len(parts) >= 4 and parts[0] == "sweb" and parts[1] == "eval":
        return parts[2]
    return None


def is_eval_call(frames):
    """True when any stack frame (module, function) belongs to official eval."""
    for module, function in frames:
        if module == EVAL_MODULE:
            return True
        if (module, function) == EVAL_CALLER:
            return True
    return False


def apply_solve_env(kwargs, folders, wheel_root, activate):
    """Mutate docker-py create kwargs for a solve container; return the folder.

    Adds the read-only wheelhouse bind mount, the BASH_ENV activation script
    mount and the solve environment. Raises if the container name is not a
    SWE-bench container name or the mapped wheelhouse folder is unavailable.
    """
    from pathlib import Path

    inst = instance_from_name(kwargs.get("name"))
    if inst is None:
        raise ValueError("unexpected container name %r" % (kwargs.get("name"),))
    folder = folders.get(inst)
    if folder not in ("py36", "py39"):
        raise ValueError("no wheelhouse folder for %r" % (inst,))
    wheel = str(Path(wheel_root) / folder)
    activate = str(Path(activate))
    if not Path(wheel).is_dir():
        raise FileNotFoundError(wheel)
    if not Path(activate).is_file():
        raise FileNotFoundError(activate)
    vols = dict(kwargs.get("volumes") or {})
    vols[wheel] = {"bind": "/wheelhouse", "mode": "ro"}
    vols[activate] = {"bind": "/opt/testbed-env.sh", "mode": "ro"}
    kwargs["volumes"] = vols
    env = kwargs.get("environment") or {}
    if isinstance(env, list):
        env = dict(item.split("=", 1) for item in env)
    env = dict(env)
    env.update(SOLVE_ENV)
    kwargs["environment"] = env
    return folder
