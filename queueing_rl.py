import argparse
import numpy as np
import pandas as pd
from numba import njit # compiles the simulation to machine code
from tqdm import tqdm # Progress bar
from concurrent.futures import ProcessPoolExecutor, as_completed # Parallel processing
import multiprocessing as mp
import os
from datetime import datetime
from load_params import SYSTEM, LEARNING, params_parser # the defaults, or the values from the yaml files

# Used in folder and file names, so no spaces or colons (Windows doesn't allow colons)
# Year-month-day_hour-minute-second-microsecond. Microseconds keep runs started in the same second apart
simulation_start_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")

# NOTE: change the SYSTEM and LEARNING values with a yaml file, or change their defaults in load_params.py
num_episodes = LEARNING["num_episodes"]
N_queue = len(SYSTEM["prob_success"])
K_time_slots = LEARNING["K_time_slots"]
KMAX = LEARNING["KMAX"] # time slots in the last episode, for averaging
C_WEIGHTS = np.ones(N_queue)
gamma = LEARNING["gamma"]
initial_packets = 0 
time_slot_length = 1 
num_workers = os.cpu_count()
epsilon = LEARNING["epsilon"] # Initial Exploration rate
queue_is_initially_on = True
BUFFER_SIZE_U = LEARNING["BUFFER_SIZE_U"] # NOTE: if U is zero, the performance should be the same as LCQ
TAU = LEARNING["TAU"] # softmax only, relative to Q: smaller = closer to a fixed order, larger = closer to an even split
SOFTMAX_GAMMA = LEARNING["SOFTMAX_GAMMA"] # softmax only, the other algorithms use gamma

# Connectivity
# Uptime of each link: the fraction of time slots it is ON (0.5 = on half the time).
# The RL agent sees the on/off status before acting, unlike prob_success, which is a hidden coinflip.
PROB_LINKED = np.array(SYSTEM["link_uptime"], dtype=float) # one value per queue
VARIABLE_CONNECTIONS = bool(np.any(PROB_LINKED < 1)) # False if every link is always on
# Note: Be careful about choosing good parameters for p_i, c_i, and lambda_i, since the rules for convergence change
# Add extra parameters code here

DEFAULT_NUMBA_SEED = 1049 # change it for one run with --numba_seed=<seed>

AVG_PROB_SUCCESS = 0.5
NUMBER_OF_RHO_VALS = 100

PREDETERMINED_PROB_SUCCESS_RET = np.array(SYSTEM["prob_success"], dtype=float)
RHO_EACH = np.array(SYSTEM["load_split"], dtype=float)
PREDETERMINED_LAMBDA_RET = PREDETERMINED_PROB_SUCCESS_RET * RHO_EACH

# Largest stable rho. Links that go down lower the load the server can handle: for every subset S
# of queues, the load of S must be less than P(at least one link in S is on) = 1 - prod(1 - PROB_LINKED).
# With every link always on, RHO_MAX is 1.
def compute_rho_max():
    uptime = PROB_LINKED if VARIABLE_CONNECTIONS else np.ones(N_queue)
    share = RHO_EACH / np.sum(RHO_EACH)
    # Only the N "most constrained first" groups can set the limit, so no need to check every subset
    with np.errstate(divide="ignore"): # log(0) when a link is always on
        order = np.argsort(share / np.log1p(-uptime))
    return np.min((1 - np.cumprod(1 - uptime[order])) / np.cumsum(share[order]))

RHO_MAX = compute_rho_max()
RHO_VALS = list(np.linspace(0.1, RHO_MAX, NUMBER_OF_RHO_VALS))

def compute_lambda_prob_success(rho):

    prob_success_ret = PREDETERMINED_PROB_SUCCESS_RET

    lmbda_ret = PREDETERMINED_LAMBDA_RET * rho / np.sum(RHO_EACH)

    return [lmbda_ret, prob_success_ret]

##########################################################################
# State indices
#
# NOTE: functions marked @njit are compiled by numba. They treat the global parameters above as
#       constants, so set parameters before it starts (see load_params.py), not while the program is running.
#
# In all of them:
#     L[i]  = number of packets in queue i
#     on[i] = True if the link of queue i is on
##########################################################################

NUM_LENGTH_STATES = (BUFFER_SIZE_U + 1)**N_queue
NUM_STATES_PDGRL = NUM_LENGTH_STATES * (2**N_queue if VARIABLE_CONNECTIONS else 1)
NUM_STATES_NEW = 2**N_queue

# A queue can be served if it is nonempty AND its link is on
@njit
def can_serve(L, on, i):
    return L[i] > 0 and on[i]

# State for the new algo: one bit per queue, 1 if the queue can be served, otherwise 0
# [0,0] -> 0
# [0,1] -> 2 (the list is backwards, in binary it should be 10 not 01)
# [1,1] -> 3
# NOTE: one bit holds both statuses, so 0 does not say whether the queue is empty or disconnected
@njit
def state_to_index_global(L, on):
    state_index = 0
    for i in range(N_queue):
        if can_serve(L, on, i):
            state_index += 2**i

    return state_index

# State for PDGRL: one base (U + 1) digit per queue for its length,
# plus one bit per queue for the link status when VARIABLE_CONNECTIONS is on
#     index = length_index + NUM_LENGTH_STATES * link_index
# Returns -1 if any queue exceeds U (outside the truncated state space, so LCQ should be used)
@njit
def PDGRL_state_to_index_global(L, on):
    PDGRL_index = 0
    for i in range(N_queue):
        if L[i] > BUFFER_SIZE_U:
            return -1
        PDGRL_index += L[i] * (BUFFER_SIZE_U + 1)**i
        if VARIABLE_CONNECTIONS and on[i]:
            PDGRL_index += NUM_LENGTH_STATES * 2**i

    return PDGRL_index

##########################################################################
# Choosing actions
##########################################################################

# Exploration rate of the policy used DURING the given episode (episode_number >= 1)
# The final episode only measures the learned policy, so it never explores. Otherwise, a state that
# drew "explore" would be stuck with a random action for all KMAX time slots.
@njit
def compute_epsilon(episode_number):
    if episode_number == num_episodes - 1:
        return 0.0
    return epsilon / (np.sqrt(episode_number - 1) + 1) # eps_0 / (sqrt(K) + 1)

# Longest CONNECTED queue. If every link is off, returns 0, since no action does anything
@njit
def longest_connected_queue(L, on):
    action = 0
    longest = -1
    for i in range(N_queue):
        if on[i] and L[i] > longest:
            longest = L[i]
            action = i

    return action

# The cmu rule: of the queues that can be served, pick the one with the highest (cost weight * service rate).
# Nothing is learned. With every link always on, this minimizes the average total packets, so it is
# the known optimum that the learned policies are compared to. With links that go down, it may not be.
# NOTE: "c" is the cost weight, not the link uptime. The cost (r_k) counts every packet equally, so
#       keep C_WEIGHTS at 1 for a fair comparison.
# If no queue can be served, returns 0, since no action does anything
@njit
def cmu_action(L, on, prob_success):
    action = 0
    highest = -np.inf
    for i in range(N_queue):
        if can_serve(L, on, i) and C_WEIGHTS[i] * prob_success[i] > highest:
            highest = C_WEIGHTS[i] * prob_success[i]
            action = i

    return action

# Coin flip: picks evenly among the queues that can be served. Nothing is learned.
# If no queue can be served, returns 0, since no action does anything
@njit
def coin_action(L, on):
    available = [i for i in range(N_queue) if can_serve(L, on, i)]
    if len(available) == 0:
        return 0
    return available[np.random.randint(len(available))]

# Epsilon-greedy action for one state, only considering queues that can be served.
# Called the first time the state is visited in an episode. q only changes at the end of an episode,
# so this is equivalent to choosing an action for every state before the episode starts.
# If no queue can be served, returns 0, since no action does anything
#
# NOTE: small change to the new algo: it used to learn that a queue can't be served by trying it once
#       (which set q to inf). Now it never picks such a queue, same as PDGRL. Trying it cost a whole
#       early episode of growing backlog, which could skew q enough to learn a worse policy.
@njit
def choose_action(q, state, L, on, episode_number):
    action = 0
    if episode_number == 0:
        return action # nothing learned yet

    # EXPLORE: uniform among the queues that can be served
    if np.random.random() < compute_epsilon(episode_number):
        count = 0
        for i in range(N_queue):
            if can_serve(L, on, i):
                count += 1
                # keep the count-th option with probability 1/count, which makes every option equally likely
                if np.random.random() * count < 1:
                    action = i

    # EXPLOIT: lowest q (expected backlog) among the queues that can be served
    else:
        lowest_q = np.inf
        for i in range(N_queue):
            if can_serve(L, on, i) and q[state, i] < lowest_q:
                lowest_q = q[state, i]
                action = i

    return action

##########################################################################
# Softmax, a version of NEW that learns a split (e.g. 80% queue 1, 20% queue 2) instead of a fixed
# order. It has the same states as NEW, and each state has its own split.
##########################################################################

# Picks a queue at random, with probability proportional to exp(-(q - lowest q) / (TAU * lowest q)),
# only considering queues that can be served. Called in every time slot. q only changes at the end of
# an episode, so the probabilities are fixed within an episode.
# weights is only passed in to reuse the same array, which is faster than creating one every time slot.
# If no queue can be served, returns 0, since no action does anything
@njit
def softmax_action(q, state, L, on, episode_number, weights):
    lowest_q = np.inf
    for i in range(N_queue):
        if can_serve(L, on, i):
            lowest_q = min(lowest_q, q[state, i])

    # Explore, or a queue hasn't been tried yet in this state: every queue is equally likely
    explore = lowest_q == 0 or np.random.random() < compute_epsilon(episode_number)

    # Each queue's slice of the wheel (0 if it can't be served)
    total = 0.0
    for i in range(N_queue):
        weights[i] = 0.0
        if can_serve(L, on, i):
            weights[i] = 1.0 if explore else np.exp(-(q[state, i] - lowest_q) / (TAU * lowest_q))
        total += weights[i]

    # Spin once, and see which slice it lands on
    spin = np.random.random() * total
    for i in range(N_queue):
        spin -= weights[i]
        if spin < 0:
            return i
    return np.argmax(weights) # no queue can be served, or a tiny rounding error

# Updates q at the end of an episode. A state can have several actions in the same episode, so each
# (state, action) pair gets one update, using its average return G over the whole episode.
@njit
def softmax_update(q, n, r_k, softmax_state_k, softmax_action_k):
    G_sum = np.zeros((NUM_STATES_NEW, N_queue))
    G_count = np.zeros((NUM_STATES_NEW, N_queue))

    G = 0.0
    for k in range(K_time_slots - 1, -1, -1):
        G = r_k[k] + SOFTMAX_GAMMA * G
        state, action = softmax_state_k[k], softmax_action_k[k]
        if state != -1:
            G_sum[state, action] += G
            G_count[state, action] += 1

    for state in range(NUM_STATES_NEW):
        for action in range(N_queue):
            if G_count[state, action] > 0:
                G_avg = G_sum[state, action] / G_count[state, action]
                n[state, action] += 1
                q[state, action] = (n[state, action] * q[state, action] + G_avg) / (n[state, action] + 1)

##########################################################################
# Simulation, used by every algorithm
#
# NEW and PDGRL only differ in their state index, and in PDGRL falling back to LCQ when a queue
# exceeds U. CMU and COIN have nothing to learn, so they skip training and only run the final episode.
# SOFTMAX has the same states as NEW, but its own way to choose actions and update q (see above).
#
# Trains for num_episodes - 1 episodes of K_time_slots, then runs one final episode of KMAX time slots
# with no learning or exploration. Returns the average total packets in the final episode.
##########################################################################

NEW, PDGRL, CMU, SOFTMAX, COIN = 0, 1, 2, 3, 4

@njit
def simulate(algo, lmbda, prob_success, prob_linked, seed):
    np.random.seed(seed) # numba has its own random generator, separate from numpy's

    num_states = NUM_STATES_PDGRL if algo == PDGRL else NUM_STATES_NEW
    q = np.zeros((num_states, N_queue))
    n = np.zeros((num_states, N_queue), dtype=np.int64)
    pi = np.zeros(num_states, dtype=np.int64)
    stamp = np.full(num_states, -1, dtype=np.int64) # the last episode in which pi[state] was chosen

    r_k = np.zeros(K_time_slots, dtype=np.int64)
    # the state, if time slot k was its first visit this episode and q should be updated, otherwise -1
    first_visit_k = np.zeros(K_time_slots, dtype=np.int64)

    # Only used by SOFTMAX
    softmax_state_k = np.zeros(K_time_slots, dtype=np.int64) # the state in time slot k, or -1 if no queue was served
    softmax_action_k = np.zeros(K_time_slots, dtype=np.int64) # the queue served in time slot k
    weights = np.zeros(N_queue)

    L = np.zeros(N_queue, dtype=np.int64)
    on = np.full(N_queue, queue_is_initially_on)

    final_queue_totals = np.zeros(N_queue, dtype=np.int64) # each queue's backlog, added up over the final episode

    first_episode = num_episodes - 1 if algo == CMU or algo == COIN else 0
    for episode_number in range(first_episode, num_episodes):
        is_final = (episode_number == num_episodes - 1)
        curr_K_time_slots = KMAX if is_final else K_time_slots
        final_total = 0
        L[:] = initial_packets

        ####################################
        # Step 3
        ####################################
        for k in range(curr_K_time_slots):

            # 1. ARRIVALS happen first (Poisson process), then each link turns on or off
            # Packets are added to the queue regardless of whether it is linked or not
            for i in range(N_queue):
                L[i] += np.random.poisson(time_slot_length * lmbda[i])
                on[i] = (np.random.random() < prob_linked[i]) if VARIABLE_CONNECTIONS else True

            # 2. See what the state is after arrivals
            state = PDGRL_state_to_index_global(L, on) if algo == PDGRL else state_to_index_global(L, on)

            # 3. CHOOSE and ACT (Process)
            is_first_visit = False
            if algo == CMU:
                action = cmu_action(L, on, prob_success)
            elif algo == SOFTMAX:
                action = softmax_action(q, state, L, on, episode_number, weights)
            elif algo == COIN:
                action = coin_action(L, on)
            elif state == -1: # outside PDGRL's state space, i.e. exceeds U, take LCQ action
                action = longest_connected_queue(L, on)
            else:
                # First visit this episode: choose an action, then keep it for the rest of the episode
                if stamp[state] != episode_number:
                    is_first_visit = True
                    pi[state] = choose_action(q, state, L, on, episode_number)
                    stamp[state] = episode_number
                action = pi[state]

            served = can_serve(L, on, action)
            if served and np.random.random() < prob_success[action]: # Bernoulli service
                L[action] -= 1

            # 4. RECORD REWARD (The penalty for the resulting backlog)
            # This should be the packets remaining AFTER you tried to serve them
            total_packets = L.sum()
            if is_final:
                final_total += total_packets # only the average is needed, so don't store every time slot
                for i in range(N_queue):
                    final_queue_totals[i] += L[i]
            else:
                r_k[k] = total_packets
                first_visit_k[k] = state if (is_first_visit and served) else -1
                if algo == SOFTMAX:
                    softmax_state_k[k] = state if served else -1
                    softmax_action_k[k] = action

        if is_final:
            return final_total / KMAX, final_queue_totals / KMAX, q, n

        ####################################
        # Step 4 & 5
        ####################################
        # Go backwards to compute the return G of each time slot, and update q on first visits.
        # The action is fixed for the whole episode, so the first visit to a state is also the
        # first visit to its (state, action) pair. (SOFTMAX is different, see softmax_update.)
        if algo == SOFTMAX:
            softmax_update(q, n, r_k, softmax_state_k, softmax_action_k)
        else:
            G = 0.0
            for k in range(K_time_slots - 1, -1, -1):
                G = r_k[k] + gamma * G
                state = first_visit_k[k]
                if state != -1:
                    action = pi[state]
                    n[state, action] += 1
                    q[state, action] = (n[state, action] * q[state, action] + G) / (n[state, action] + 1)

        ####################################
        # Step 6
        ####################################
        # The policy update happens in step 3: choose_action() picks the action for a state
        # the first time it is visited in the next episode.

    return np.nan, np.full(N_queue, np.nan), q, n # only reached if num_episodes is 0

#########################################################################
#
# Algorithms
#
# NOTE: PICK AN ALGORITHM FROM THE COMMAND LINE, ONE PER RUN:
#       python3 queueing_rl.py --new
#       python3 queueing_rl.py --pdgrl
#       python3 queueing_rl.py --cmu
#       python3 queueing_rl.py --softmax
#       python3 queueing_rl.py --coin
#
#########################################################################

# Each rho value gets its own seed, computed from numba_seed and its position i in RHO_VALS.
# So the results don't depend on which worker runs which rho, or on num_workers.
def compute_rho_seed(numba_seed, i):
    return np.random.SeedSequence([numba_seed, i]).generate_state(1)[0]

def worker_new(i, rho, numba_seed, store_qtable):
    lambda_current, prob_success_current = compute_lambda_prob_success(rho)
    avg_total_packets, avg_queue_packets, q, n = simulate(NEW, lambda_current, prob_success_current, PROB_LINKED, compute_rho_seed(numba_seed, i))

    result = {"avg_total_packets": avg_total_packets, "avg_queue_packets": avg_queue_packets}
    if store_qtable:
        result["q_table"] = q
        result["visits"] = n
    return i, result

def worker_pdgrl(i, rho, numba_seed, store_qtable): # no q-table is stored for pdgrl
    lambda_current, prob_success_current = compute_lambda_prob_success(rho)
    avg_total_packets, avg_queue_packets, _, _ = simulate(PDGRL, lambda_current, prob_success_current, PROB_LINKED, compute_rho_seed(numba_seed, i))

    return i, {"avg_total_packets": avg_total_packets, "avg_queue_packets": avg_queue_packets}

def worker_cmu(i, rho, numba_seed, store_qtable): # no q-table is stored for cmu
    lambda_current, prob_success_current = compute_lambda_prob_success(rho)
    avg_total_packets, avg_queue_packets, _, _ = simulate(CMU, lambda_current, prob_success_current, PROB_LINKED, compute_rho_seed(numba_seed, i))

    return i, {"avg_total_packets": avg_total_packets, "avg_queue_packets": avg_queue_packets}

def worker_softmax(i, rho, numba_seed, store_qtable):
    lambda_current, prob_success_current = compute_lambda_prob_success(rho)
    avg_total_packets, avg_queue_packets, q, n = simulate(SOFTMAX, lambda_current, prob_success_current, PROB_LINKED, compute_rho_seed(numba_seed, i))

    result = {"avg_total_packets": avg_total_packets, "avg_queue_packets": avg_queue_packets}
    if store_qtable:
        result["q_table"] = q
        result["visits"] = n
    return i, result

def worker_coin(i, rho, numba_seed, store_qtable): # no q-table is stored for coin
    lambda_current, prob_success_current = compute_lambda_prob_success(rho)
    avg_total_packets, avg_queue_packets, _, _ = simulate(COIN, lambda_current, prob_success_current, PROB_LINKED, compute_rho_seed(numba_seed, i))

    return i, {"avg_total_packets": avg_total_packets, "avg_queue_packets": avg_queue_packets}

##########################################################################
# Run the chosen algorithm
##########################################################################

# name -> worker function
ALGORITHMS = {
    "new": worker_new,
    "pdgrl": worker_pdgrl,
    "cmu": worker_cmu,
    "softmax": worker_softmax,
    "coin": worker_coin,
}

# Each result goes in its own csv file, with one row per rho
CSV_FILES = {
    "avg_total_packets": "packets_vs_rho.csv",
    "avg_queue_packets": "queue_packets_vs_rho.csv",
}

# A result with several numbers per rho gets one column each: name_1, name_2, ...
def save_csv_files(output_folder, results):
    for name, file in CSV_FILES.items():
        table = pd.DataFrame({"rho": RHO_VALS})
        values = results[name]
        if values.ndim == 1:
            table[name] = values
        else:
            for j in range(values.shape[1]):
                table[f"{name}_{j + 1}"] = values[:, j]
        table.to_csv(os.path.join(output_folder, file), index=False)

# One row per (rho, state). A state is the set of queues that can be served (bit i = queue i + 1)
def save_qtable_csv(output_folder, results):
    rows = []
    for r, rho in enumerate(RHO_VALS):
        for state in range(NUM_STATES_NEW):
            servable = [str(i + 1) for i in range(N_queue) if state & 2**i]
            row = {"rho": rho, "state": state, "servable_queues": " ".join(servable) or "none"}
            for i in range(N_queue):
                row[f"q_{i + 1}"] = results["q_table"][r, state, i]
            for i in range(N_queue):
                row[f"visits_{i + 1}"] = int(results["visits"][r, state, i])
            rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(output_folder, "q_table_vs_rho.csv"), index=False)

# Saves every result so far. Writing to a temporary file and then renaming it means a crash
# can never leave a half-written checkpoint. np.savez adds .npz to names that don't end in it
def save_checkpoint(output_folder, results, finished):
    temporary_file = os.path.join(output_folder, "checkpoint.tmp.npz")
    np.savez(temporary_file, rho=RHO_VALS, finished=finished, **results)
    os.replace(temporary_file, os.path.join(output_folder, "checkpoint.npz"))

def main(algo, numba_seed, store_qtable):
    worker = ALGORITHMS[algo]
    label = algo.upper() # "NEW", "PDGRL", "CMU", "SOFTMAX" or "COIN", used in output folder and file names

    # Every file from this run goes in its own new folder
    output_folder = f"{label}_simulation_{simulation_start_time}"
    os.makedirs(output_folder)

    with open(os.path.join(output_folder, "simulation_params.txt"), "w") as file:
        file.write(f"Simulation Data for {label} Algorithm {simulation_start_time}\n\n")
        file.write("----------------------------------------------------------------------------\n\n")
        file.write(f"numba_seed = {numba_seed}\n")
        file.write(f"system_params = {SYSTEM['name']}\n")
        file.write(f"learning_params = {LEARNING['name']}\n")
        file.write(f"num_episodes = {num_episodes}\n")
        file.write(f"KMAX = {KMAX}\n")
        file.write(f"N_queue = {N_queue}\n")
        file.write(f"K_time_slots = {K_time_slots}\n")
        file.write(f"BUFFER_SIZE_U = {BUFFER_SIZE_U}\n")
        file.write(f"C_WEIGHTS = {C_WEIGHTS}\n")
        file.write(f"gamma = {gamma}\n")
        file.write(f"TAU = {TAU}\n")
        file.write(f"SOFTMAX_GAMMA = {SOFTMAX_GAMMA}\n")
        file.write(f"initial_packets = {initial_packets}\n")
        file.write(f"time_slot_length = {time_slot_length}\n")
        file.write(f"num_workers = {num_workers}\n")
        file.write(f"epsilon = {epsilon}\n")
        file.write(f"queue_is_initially_on = {queue_is_initially_on}\n")

        file.write(f"VARIABLE_CONNECTIONS = {VARIABLE_CONNECTIONS}\n")
        file.write(f"PROB_LINKED = {PROB_LINKED}\n")
        file.write(f"RHO_MAX = {RHO_MAX}\n")

        file.write(f"AVG_PROB_SUCCESS = {AVG_PROB_SUCCESS}\n")
        file.write(f"NUMBER_OF_RHO_VALS = {NUMBER_OF_RHO_VALS}\n")
        #file.write(f"MAX_LOAD = {MAX_LOAD}\n")
        file.write(f"RHO_VALS = {[f'{x:.3f}' for x in RHO_VALS]}\n")

        file.write(f"PREDETERMINED_PROB_SUCCESS_RET = {PREDETERMINED_PROB_SUCCESS_RET} \n")

        file.write(f"RHO_EACH = {RHO_EACH}\n")
        file.write(f"PREDETERMINED_LAMBDA_RET = {PREDETERMINED_LAMBDA_RET}\n")

        file.write("def compute_lambda_prob_success(rho):\n")

        file.write("    prob_success_ret = PREDETERMINED_PROB_SUCCESS_RET\n")

        file.write("    lmbda_ret = PREDETERMINED_LAMBDA_RET * rho / np.sum(RHO_EACH)\n")

        file.write("    return [lmbda_ret, prob_success_ret]\n")

    # rho = sum lambda
    x_axis = RHO_VALS

    # name -> array with one row per rho. finished says which rho values are done
    results = {}
    finished = np.zeros(len(x_axis), dtype=bool)

    with ProcessPoolExecutor(max_workers=num_workers) as executor:

        futures = []

        for i, rho in enumerate(x_axis):

            # submit job (DO NOT wait here)
            futures.append(executor.submit(worker, i, rho, numba_seed, store_qtable))

        # now collect results as they finish
        for f in tqdm(as_completed(futures), total=len(futures)):

            i, result = f.result()
            for name, value in result.items():
                if name not in results: # the first result sets the array's shape. NaN = not finished yet
                    results[name] = np.full((len(x_axis), *np.shape(value)), np.nan)
                results[name][i] = value
            finished[i] = True
            save_checkpoint(output_folder, results, finished)

    save_csv_files(output_folder, results)
    if "q_table" in results: # only new and softmax, with --store_qtable=ON
        save_qtable_csv(output_folder, results)
    os.remove(os.path.join(output_folder, "checkpoint.npz")) # the csv files now hold everything in it

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Queueing RL simulation", parents=[params_parser])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--new", dest="algo", action="store_const", const="new", help="run the new algorithm")
    group.add_argument("--pdgrl", dest="algo", action="store_const", const="pdgrl", help="run the PDGRL algorithm")
    group.add_argument("--cmu", dest="algo", action="store_const", const="cmu", help="run the cmu rule (no learning)")
    group.add_argument("--softmax", dest="algo", action="store_const", const="softmax", help="run the softmax version of the new algorithm")
    group.add_argument("--coin", dest="algo", action="store_const", const="coin", help="pick evenly at random among the available queues (no learning)")
    parser.add_argument("--numba_seed", type=int, default=DEFAULT_NUMBA_SEED, help="random seed for the simulation, 0 or larger (default: %(default)s)")
    parser.add_argument("--store_qtable", choices=["ON", "OFF"], default="OFF", help="save the q-table and visit counts of new and softmax in q_table_vs_rho.csv (default: %(default)s)")
    args = parser.parse_args()
    if args.numba_seed < 0:
        parser.error("--numba_seed must be 0 or larger")

    mp.set_start_method("spawn", force=True)
    main(args.algo, args.numba_seed, args.store_qtable == "ON")

