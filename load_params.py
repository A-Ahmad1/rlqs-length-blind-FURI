# Reads the --system_params and --learning_params yaml files for queueing_rl.py.
# Run it on its own to only check the files: python3 load_params.py --system_params=<file>
import argparse
import yaml

# The queueing system. A system file must set every one of these
DEFAULT_SYSTEM = {
    "name": "identical",
    "prob_success": [0.9, 0.9], # p: chance that serving a queue works, one value per queue
    "load_split": [0.5, 0.5],   # share of the load of each queue. Only the ratios matter, so [2, 1] works
    "link_uptime": [0.5, 0.5],  # c: fraction of time slots each link is on. All 1 = always on
}

# How the algorithms learn. A learning file needs a name, and only the settings it changes
DEFAULT_LEARNING = {
    "name": "default",
    "num_episodes": 20000,  # including the final one
    "K_time_slots": 1000,   # time slots per training episode
    "KMAX": 1000000,        # time slots in the final episode, which measures the average backlog
    "gamma": 0.95,          # discount factor of NEW and PDGRL
    "epsilon": 1,           # initial exploration rate
    "BUFFER_SIZE_U": 20,    # PDGRL only. If it is 0, the performance should be the same as LCQ
    "TAU": 0.003,           # softmax only, relative to Q: smaller = closer to a fixed order
    "SOFTMAX_GAMMA": 0.99,  # softmax only, discount factor
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def is_number(x):
    return type(x) in (int, float)

def check_system(params):
    for key in ("prob_success", "load_split", "link_uptime"):
        values = params[key]
        require(isinstance(values, list) and values and all(is_number(x) for x in values),
                f"{key} must be a list of numbers, got {values}")
        require(len(values) == len(params["prob_success"]),
                f"{key} has {len(values)} values, but prob_success has {len(params['prob_success'])}")
        require(all(x > 0 for x in values), f"{key} must be above 0, got {values}")
        if key != "load_split":
            require(all(x <= 1 for x in values), f"{key} can't be above 1, got {values}")

def check_learning(params):
    for key, value in params.items():
        if key == "name":
            continue
        require(is_number(value), f"{key} must be a number, got {value!r}")
        require(value >= 0, f"{key} can't be negative, got {value}")
        if key in ("num_episodes", "K_time_slots", "KMAX", "BUFFER_SIZE_U"):
            require(type(value) is int, f"{key} must be a whole number, got {value}")
        if key in ("num_episodes", "K_time_slots", "KMAX", "TAU"):
            require(value > 0, f"{key} must be above 0, got {value}")
        if key in ("gamma", "SOFTMAX_GAMMA", "epsilon"):
            require(value <= 1, f"{key} can't be above 1, got {value}")

# No file: returns the defaults. A bad file stops the program with a one-line message
def load_params(file, defaults, required, check):
    if file is None:
        return defaults
    try:
        with open(file) as f:
            params = yaml.safe_load(f)
        require(isinstance(params, dict), "expected lines like 'name: value'")
        unknown = [key for key in params if key not in defaults]
        missing = [key for key in required if key not in params]
        require(not unknown, f"unknown {unknown}, choose from {list(defaults)}")
        require(not missing, f"missing {missing}")
        check(params)
    except (OSError, yaml.YAMLError, ValueError) as error:
        raise SystemExit(f"Problem with {file}: {error}")
    return defaults | params # the file's values replace the defaults

# Read as soon as this file is imported, because numba and the worker processes need the values then
params_parser = argparse.ArgumentParser(add_help=False)
params_parser.add_argument("--system_params", help="yaml file describing the queueing system")
params_parser.add_argument("--learning_params", help="yaml file with the learning settings")
params_args = params_parser.parse_known_args()[0]

SYSTEM = load_params(params_args.system_params, DEFAULT_SYSTEM, DEFAULT_SYSTEM, check_system)
LEARNING = load_params(params_args.learning_params, DEFAULT_LEARNING, ["name"], check_learning)
