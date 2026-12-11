import numpy as np
import random
import pandas as pd
from tqdm import tqdm # Progress bar
from concurrent.futures import ProcessPoolExecutor, as_completed # Parallel processing
import multiprocessing as mp
import os
from itertools import product # for PDGRL algorithm S_tilde generation
from openpyxl import load_workbook # excel output
import traceback
from datetime import datetime

simulation_start_time = datetime.now()

num_episodes = 20000
N_queue = 2
K_time_slots = 1000 #ALT: do 2k iter per ep, then at last do KMAX for averaging##### OLD: #32000 for 1 mil
KMAX = 1000000 # ALT: KMAX for last ep averaging
C_WEIGHTS = np.ones(N_queue)
gamma = 0.95
initial_packets = 0 
time_slot_length = 1 
num_workers = os.cpu_count()
epsilon = 1 # Initial Exploration rate
queue_is_initially_on = True
BUFFER_SIZE_U = 100 # NOTE: if U is zero, the performance should be the same as LCQ

# Connectivity
# NOTE: Add to simulation data txt file
VARIABLE_CONNECTIONS = False # do we use c_i connectivity status to server given a particular queue?
# Note: Be careful about choosing good parameters for p_i, c_i, and lambda_i, since the rules for convergence change
# Add extra parameters code here

AVG_PROB_SUCCESS = 0.5
NUMBER_OF_RHO_VALS = 100
RHO_VALS = list(np.linspace(0.1,0.95, NUMBER_OF_RHO_VALS))

### Pick one
# PREDETERMINED_PROB_SUCCESS_RET = np.ones(N_queue) * AVG_PROB_SUCCESS
# PREDETERMINED_PROB_SUCCESS_RET = np.clip(np.random.dirichlet(np.ones(N_queue)) * AVG_PROB_SUCCESS, 0.05, 0.99) # avoid degenerate behavior by clipping
# PREDETERMINED_PROB_SUCCESS_RET = np.clip(np.random.uniform(-0.1, 0.1, N_queue) + AVG_PROB_SUCCESS, 0.05, 0.99)
PREDETERMINED_PROB_SUCCESS_RET = np.array([0.9,0.1]) # np.array([0.9, 0.6, 0.3, 0.1]) #  # Fill in the array

# Pick one
# PREDETERMINED_LAMBDA_RET = np.random.dirichlet(np.ones(N_queue))
RHO_EACH = np.array([0.8,0.2]) # np.array([0.60, 0.15, 0.15, 0.10]) #  # sum to 1
PREDETERMINED_LAMBDA_RET = PREDETERMINED_PROB_SUCCESS_RET * RHO_EACH

def compute_lambda_prob_success(rho):

    prob_success_ret = PREDETERMINED_PROB_SUCCESS_RET

    lmbda_ret = PREDETERMINED_LAMBDA_RET * rho / np.sum(RHO_EACH)

    return [lmbda_ret, prob_success_ret]

#############################################
# PDGRL Efficiency Constants
#############################################
# EFFICIENCY BONUS FOR STEP 6 IN EPISODE COMPUTATIONS
# vectorized with numpy arrays instead of using a for loop...
S_EFFICIENCY = (BUFFER_SIZE_U + 1)**N_queue
STATES_EFFICIENCY = np.arange(S_EFFICIENCY)[:, None]                          # (S, 1)
POWERS_EFFICIENCY = (BUFFER_SIZE_U + 1) ** np.arange(N_queue)      # (N,)
EMPTY_EFFICIENCY = ((STATES_EFFICIENCY // POWERS_EFFICIENCY) % (BUFFER_SIZE_U + 1)) == 0 # (S, N) boolean    

# Create the Queue class
# Holds num_packets in the queue i
# the length of the queue is initialized, and at each step the number of packets in the queue is updated
# based on the specified lambda value. 
class Queue:
    # Specify initial number of packets in queue, how many packets the queue can hold buffer_length, and arrival of packets per unit time lambda
    def __init__(self, initial_packets, buffer_length, lmbda, prob_success, c_weight): # technically name collision/variable shadowing
        self.num_packets = initial_packets
        self.buffer_length = buffer_length
        
        self.c_weight = c_weight
        self.lmbda = lmbda
        self.prob_success = prob_success
        self.is_linked = queue_is_initially_on

        self.exceeds_U = self.num_packets > self.buffer_length

        self.update_U()
        self.update_s()
        
    # Run for some len_time corresponding to length of time in slot k
    # and add the number of packets to this queue based on that len_time and lambda for the poisson distribution of packet arrival
    def step(self, len_time):
        # Packets will be added to the queue regardless of whether linked or not

        #### POISSON PROCESS
        additional_packets = np.random.poisson(len_time * self.lmbda)

        #### BERNOULLI PROCESS
        # additional_packets = np.random.binomial(len_time, self.lmbda) 


        self.num_packets = self.num_packets + additional_packets

        self.update_U()
        self.update_s()

        # Update queue's link status to server
        self.update_link()
        

    # Process one packet from the queue, should be called based on the Action (i.e. if the action is for queue 4, then queue 4 should be process'ed)
    # Must process **after** taking a step. otherwise could mess with the update_link() 
    def process(self):
        if (random.random() < self.prob_success): # If successful, then process. Otherwise, do nothing
            if (self.num_packets > 0):
                self.num_packets = self.num_packets - 1

            self.update_U()
            self.update_s()
        # Don't do anything if link is off.

    ##########################################################################
    #
    # Internal Helper Functions
    # 
    ##########################################################################
    def update_s(self):
        if (self.num_packets == 0):
            self.s = 0
        else:
            self.s = 1

    def update_U(self):
        self.exceeds_U = self.num_packets > self.buffer_length

    def update_link(self):
        pass
        # self.is_linked = (random.random() < self.prob_success) 
        # should be updated to:
        # self.is_linked = (random.random() < self.prob_linked) # where prob_linked is C

# Create a QueueSystem class
# Uses a list to hold all the queues
# Also holds the queue_system_state array, array of 0s and 1s corresponding to whether the queues are full
class QueueSystem:
    # Change packets_per_queue and lmbda to lists/arrays for better generalization
    # Probably the buffer_length should be the same for all
    def __init__(self, num_queues, packets_per_queue, buffer_length, lmbda, prob_success, c_weights):
        self.queue_system = []
        self.queue_system_state = np.zeros(num_queues, dtype=int)
        self.queue_system_state_PDGRL = np.zeros(num_queues, dtype=int)
        
        self.sys_exceeds_U = False # just an initialization. will be updated in update_system_state

        for i in range(num_queues):
            lmbda_curr = lmbda[i]
            prob_success_curr = prob_success[i]
            c_curr = c_weights[i]
            queue_curr = Queue(packets_per_queue, buffer_length, lmbda_curr, prob_success_curr, c_curr)
            self.queue_system.append(queue_curr)

        self.update_system_state()

    # makes each queue run one step for specified len_time
    def step_all(self, len_time):
        for queue in self.queue_system:
            queue.step(len_time)

        self.update_system_state()


    # INDEPENDENT OF QUEUE TO SERVER LINK
    # Meant more for efficiency in the program
    # resets an already allocated queue_system object instead of
    # generating an entirely new one.
    def reset_system(self):
        for queue in self.queue_system:
            queue.num_packets = 0
            queue.update_U()
            queue.update_s() 
            # don't update link

        self.update_system_state()

    #########################################################################
    # Note: need to use the following functions rather than just calling
    #       the queues directly, so that the system_state is updated
    #########################################################################
    
    # step a specified queue
    def step_queue(self, queue_num, len_time): 
        self.queue_system[queue_num].step(len_time)
        
        self.update_system_state()

    # process one packet in a specified queue
    def process_queue(self, queue_num):
        self.queue_system[queue_num].process()

        self.update_system_state()

    # used for the 2^N state spaces input to q(state, Action), to avoid a weird mess of input indices
    # ONLY for new algo
    def state_to_index(self):
        state_index = 0
        
        for index in range(len(self.queue_system_state)):
            state_index += self.queue_system_state[index] * (2**index)
        
        return int(state_index)
        
    #########################################################################
    # Helper function(s)
    #########################################################################

    # NOTE: small efficiency increase here is possible.
    #       instead of looping through the entire queue with a function, 
    #       just update that particular index of queue_system_state that got updated
    #       only really matters for very large queues
    def update_system_state(self):
        self.sys_exceeds_U = False
        for index in range(len(self.queue_system)):
            self.queue_system_state[index] = self.queue_system[index].s
            self.queue_system_state_PDGRL[index] = self.queue_system[index].num_packets

            if (self.queue_system[index].exceeds_U):
                self.sys_exceeds_U = True
            
            
# generally a very useful function to have globally
# [Q0.s, Q1.s, Q2.s, ...]
# [0,0] -> 0
# [0,1] -> 2 (the list is backwards, in binary it should be 10 not 01)
# ...
# [1,1] -> 3
# etc
def state_to_index_global(state):
    state_index = 0
    for index in range(len(state)):
        state_index += state[index] * (2**index)
        
    return int(state_index)

# similar to state_to_index_global function, just base U instead of base 2
# NOTE: wrong answer when exceeds_U is true !
# Make sure only to use this function when exceeds_U is false, otherwise should be implementing LCQ
def PDGRL_state_to_index_global(state_PDGRL):
    PDGRL_index = 0
    for index in range(len(state_PDGRL)):
        PDGRL_index += state_PDGRL[index] * ((BUFFER_SIZE_U + 1) ** index)

    return int(PDGRL_index)

#########################################################################
#
# Algorithms
#
# NOTE: COMMENT OUT AN ALGORITHM, RUN ONLY ONE AT A TIME AND STORE DATA
#       FOR LATER ANALYSIS
#
#########################################################################

##########################################################################
# New algo
##########################################################################

# def compute_ynew(lambda_current, prob_success_current):
#     q = np.zeros([2**N_queue, N_queue])
#     n = np.zeros([2**N_queue, N_queue])
#     pi = np.zeros([2**N_queue])

#     # Changing K time slot iterations count proportional to sqrt episode k 
#     K_time_slots_max = KMAX # ALT ######int(K_time_slots*(np.sqrt(num_episodes)+1))

#     S_k = np.zeros([K_time_slots_max, N_queue], dtype=int)
#     A_k = np.zeros(K_time_slots_max, dtype=int)
#     r_k = np.zeros(K_time_slots_max, dtype=int)

#     final_rk = np.zeros(K_time_slots_max, dtype=int)

#     # NOTE: Faster to just make a q_sys and reset it to 0 each time, rather than re-instantiate it over>
#     q_sys = QueueSystem(N_queue, initial_packets, BUFFER_SIZE_U, lambda_current, prob_success_current, C_WEIGHTS) # initial_packets = 0 ->

#     for episode_number in tqdm(range(num_episodes)):
#         final_rk = compute_episode_new_algo(q_sys, q, n, pi, S_k, A_k, r_k, episode_number)

#     ynew = np.average(final_rk)
#     # print("cost, q, table:")
#     # print(q)
#     # print("lambda_vals:", lambda_current, "p = mu vals:", prob_success_current)
#     return ynew

# def compute_episode_new_algo(q_sys, q, n, pi, S_k, A_k, r_k, episode_number):
#     q_sys.reset_system()

#     #### ALT #####
#     if (episode_number == num_episodes-1):
#         curr_K_time_slots = KMAX # Maybe a bad idea to use KMAX instead of K_time_slots_max? probably doesn't matter 
#     else:
#         curr_K_time_slots = K_time_slots 
    
#     ####################################
#     # Step 3
#     ####################################

#     for k in range(curr_K_time_slots):

#         # 1. ARRIVALS happen first
#         q_sys.step_all(time_slot_length)

#         # 2. See what the state is after arrivals
#         S_k[k] = q_sys.queue_system_state

#         # 3. CHOOSE and ACT (Process)
#         A_k[k] = pi[q_sys.state_to_index()]
#         q_sys.process_queue(A_k[k])
#         # 4. RECORD REWARD (The penalty for the resulting backlog)
#         # This should be the packets remaining AFTER you tried to serve them
#         r_k[k] = 0
#         for queue in q_sys.queue_system:
#             r_k[k] += queue.num_packets


#     ####################################
#     # Step 4 & 5
#     ####################################
#     # Optmized for better memory effficiency
#     # Previous steps 4&5 blew up memory at 100,000 = K and episodes = 100

#     visited_pairs = [(state_to_index_global(S_k[k]), A_k[k]) for k in range(curr_K_time_slots)]

#     # -----------------------
#     # PASS 1: compute returns
#     # -----------------------
#     G = np.zeros(curr_K_time_slots)
#     G_t = 0

#     for k in reversed(range(curr_K_time_slots)):
#         G_t = r_k[k] + gamma * G_t
#         G[k] = G_t

#     # -----------------------
#     # PASS 2: first-visit updates
#     # -----------------------
#     seen = set()

#     # Update Time_slot_length with episode number
#     # Place more emphasis on learning from later episodes, as compared to equally among all episodes.
#     # Note: this may or may not mean "stronger influence from later episodes"
#     #       it mostly just means we arent wasting time_slots on stupid decisions at the start of the episodes run
#     for k in range(curr_K_time_slots):
#         state, action = visited_pairs[k]

#         if (state, action) not in seen:
#             n[state,action] += 1

#             is_nonempty = ((state >> action) & 1) == 1
#             if(is_nonempty):
#                 q[state, action] = ((n[state, action])*(q[state, action]) + G[k]) / (n[state, action] + 1)

#             else:
#                 q[state, action] = np.inf

#             seen.add((state, action))
    
#     ####################################
#     # Step 6
#     ####################################
#     for state in range(2**N_queue):
#         # EXPLORE
#         if np.random.rand() < epsilon/(np.sqrt(episode_number)+1): # eps_0 / (sqrt(K) + 1)
#             valid_actions = np.where(q[state] != np.inf)[0]
#             if len(valid_actions) > 0:
#                 pi[state] = np.random.choice(valid_actions)
#             else:
#                 pi[state] = 0 # Default for state 000
#         # EXPLOIT
#         else:
#             pi[state] = np.argmin(q[state])

#     return r_k

# def worker_new(i_rho):
#     i, rho = i_rho

#     # compute lambda from rho
#     lambda_current, prob_success_current = compute_lambda_prob_success(rho)

#     # run full simulation
#     y = compute_ynew(lambda_current, prob_success_current)

#     return i, y

# def main():
#     with open(f"simulation_data_{simulation_start_time}.txt", "w") as file:
#         file.write(f"Simulation Data for New Algorithm {simulation_start_time}\n\n")
#         file.write("----------------------------------------------------------------------------\n\n")
#         file.write(f"num_episodes = {num_episodes}\n")
#         file.write(f"N_queue = {N_queue}\n")
#         file.write(f"K_time_slots = {K_time_slots}\n")
#         file.write(f"BUFFER_SIZE_U = {BUFFER_SIZE_U}\n")
#         file.write(f"C_WEIGHTS = {C_WEIGHTS}\n")
#         file.write(f"gamma = {gamma}\n")
#         file.write(f"initial_packets = {initial_packets}\n")
#         file.write(f"time_slot_length = {time_slot_length}\n")
#         file.write(f"num_workers = {num_workers}\n")
#         file.write(f"epsilon = {epsilon}\n")
#         file.write(f"queue_is_initially_on = {queue_is_initially_on}\n")

#         file.write(f"AVG_PROB_SUCCESS = {AVG_PROB_SUCCESS}\n")
#         file.write(f"NUMBER_OF_RHO_VALS = {NUMBER_OF_RHO_VALS}\n")
#         file.write(f"RHO_VALS = {[f'{x:.3f}' for x in RHO_VALS]}\n")

#         file.write(f"PREDETERMINED_PROB_SUCCESS_RET = {PREDETERMINED_PROB_SUCCESS_RET} \n")

#         file.write(f"RHO_EACH = {RHO_EACH}\n")
#         file.write(f"PREDETERMINED_LAMBDA_RET = {PREDETERMINED_LAMBDA_RET}\n")

#         file.write("def compute_lambda_prob_success(rho):\n")

#         file.write("    prob_success_ret = PREDETERMINED_PROB_SUCCESS_RET\n")

#         file.write("    lmbda_ret = PREDETERMINED_LAMBDA_RET * rho / np.sum(RHO_EACH)\n")

#         file.write("    return [lmbda_ret, prob_success_ret]\n")

#     # rho = sum lambda
#     x_axis = RHO_VALS

#     # average of total queue packets (rk) for the latest episode
#     y_new = np.zeros(len(x_axis))

#     with ProcessPoolExecutor(max_workers=num_workers) as executor:

#         futures = []

#         for i, rho in enumerate(x_axis):

#             # submit job (DO NOT wait here)
#             futures.append(executor.submit(worker_new, (i, rho)))

#         # now collect results as they finish
#         for f in tqdm(as_completed(futures), total=len(futures)):

#             i, y = f.result()
#             y_new[i] = y
#             np.savez(f"checkpoint_{simulation_start_time}.npz", rho=x_axis, y_new=y_new, prob_success_array=PREDETERMINED_PROB_SUCCESS_RET, lmbda_array=PREDETERMINED_LAMBDA_RET, index=i)

#     np.savez(f'NEW_{simulation_start_time}.npz', rho=x_axis, y_new=y_new, prob_success_array=PREDETERMINED_PROB_SUCCESS_RET, lmbda_array=PREDETERMINED_LAMBDA_RET)

#     df = pd.DataFrame({
#         'rho': x_axis,
#         'avg tot packets (NEW algo)': y_new,
#     })

#     with pd.ExcelWriter(f"NEW_{simulation_start_time}.xlsx", engine='openpyxl') as writer:
#         df.to_excel(writer, sheet_name='Sheet1', index=False)
#         sheet = writer.sheets['Sheet1']
#         sheet['C1'] = "p_array"  # write directly to C1
#         sheet['C2'] = str(PREDETERMINED_PROB_SUCCESS_RET)
#         sheet['D1'] = "lambda_array"
#         sheet['D2'] = str(PREDETERMINED_LAMBDA_RET)

# if __name__ == "__main__":
#     mp.set_start_method("spawn", force=True)
#     main()


##########################################################################
# PDGRL algo
##########################################################################

def compute_ypdgrl(lambda_current, prob_success_current):
    # This function is the setup
    q = np.zeros([(BUFFER_SIZE_U + 1)**N_queue, N_queue])
    q[EMPTY_EFFICIENCY] = np.inf
    n = np.zeros([(BUFFER_SIZE_U + 1)**N_queue, N_queue])
    pi = np.zeros([(BUFFER_SIZE_U + 1)**N_queue])

    # Changing K time slot iterations count proportional to sqrt episode k 
    K_time_slots_max = KMAX # ALT ######int(K_time_slots*(np.sqrt(num_episodes)+1))

    S_k = np.zeros([K_time_slots_max, N_queue], dtype=int)
    A_k = np.zeros(K_time_slots_max, dtype=int)
    r_k = np.zeros(K_time_slots_max, dtype=int)

    final_rk = np.zeros(K_time_slots_max, dtype=int)

    # NOTE: Faster to just make a q_sys and reset it to 0 each time, rather than re-instantiate it over and over
    q_sys = QueueSystem(N_queue, initial_packets, BUFFER_SIZE_U, lambda_current, prob_success_current, C_WEIGHTS)

    for episode_number in tqdm(range(num_episodes)):
        final_rk = compute_episode_pdgrl_algo(q_sys, q, n, pi, S_k, A_k, r_k, episode_number)

    ypdgrl = np.average(final_rk)

    return ypdgrl

def compute_episode_pdgrl_algo(q_sys, q, n, pi, S_k, A_k, r_k, episode_number):
    # This function is the actual computations
    q_sys.reset_system()

    #### ALT #####
    if (episode_number == num_episodes-1):
        curr_K_time_slots = KMAX # Maybe a bad idea to use KMAX instead of K_time_slots_max? probably doesn't matter 
    else:
        curr_K_time_slots = K_time_slots 
    
    ####################################
    # Step 3
    ####################################

    for k in range(curr_K_time_slots):

        # 1. ARRIVALS happen first
        q_sys.step_all(time_slot_length)

        # 2. See what the state is after arrivals
        S_k[k] = q_sys.queue_system_state_PDGRL # maybe just store PDGRL_state_to_index_global(q_sys.queue_system_state_PDGRL)
                                                # test out this potential optimization if running out of RAM
                                                # would save a little bit of space, but I doubt it would be substantial

        # 3. CHOOSE and ACT (Process)
        # if outside state space, i.e. exceeds U, take LCQ action
        if (q_sys.sys_exceeds_U):
            # # maxweight action (dont do this, just for the counterexample)
            # A_k[k] = max(range(len(q_sys.queue_system)), key=lambda i: (q_sys.queue_system[i].num_packets*q_sys.queue_system[i].prob_success))


            longest_queue_index = 0
            for index in range(len(q_sys.queue_system)): # looks at index 0 more than once, but this really doesn't matter that much
                if (q_sys.queue_system[index].num_packets > q_sys.queue_system[longest_queue_index].num_packets):
                    longest_queue_index = index
            
            A_k[k] = longest_queue_index
        else:
            A_k[k] = pi[PDGRL_state_to_index_global(S_k[k])]
        ######A_k[k] = pi[q_sys.state_to_index()] # for 2^N not U^N algo
        q_sys.process_queue(A_k[k])
        # 4. RECORD REWARD (The penalty for the resulting backlog)
        # This should be the packets remaining AFTER you tried to serve them
        r_k[k] = 0
        for queue in q_sys.queue_system:
            r_k[k] += queue.num_packets


    ####################################
    # Step 4 & 5
    ####################################
    # Optmized for better memory effficiency
    # Previous steps 4&5 blew up memory at 100,000 = K and episodes = 100
    visited_pairs = []
    for k in range(curr_K_time_slots):
        if (PDGRL_state_to_index_global(S_k[k]) <= ((BUFFER_SIZE_U + 1)**N_queue - 1)):# Max number with N-queue number of "bits" that are base U instead of base 2
            visited_pairs.append((PDGRL_state_to_index_global(S_k[k]), A_k[k]))
        else:
            visited_pairs.append((-1,-1)) # tells us that, at this timeslot k, there was not a valid visited pair within the state space (i.e. LCQ was used)
            #NOTE: We should make sure there is a visited pair for each index k, for the rest of the STEP 5 code to work.

    #visited_pairs = [(PDGRL_state_to_index_global(S_k[k]), A_k[k]) for k in range(curr_K_time_slots)]

    # -----------------------
    # PASS 1: compute returns
    # -----------------------
    G = np.zeros(curr_K_time_slots)
    G_t = 0

    for k in reversed(range(curr_K_time_slots)):
        G_t = r_k[k] + gamma * G_t
        G[k] = G_t

    # -----------------------
    # PASS 2: first-visit updates
    # -----------------------
    seen = set()
    seen.add((-1, -1)) # ignore invalid (state, action) pair for visited_pairs

    # Update Time_slot_length with episode number
    # Place more emphasis on learning from later episodes, as compared to equally among all episodes.
    # Note: this may or may not mean "stronger influence from later episodes"
    #       it mostly just means we arent wasting time_slots on stupid decisions at the start of the episodes run
    for k in range(curr_K_time_slots):
        state, action = visited_pairs[k]
        if (state, action) not in seen:
            n[state,action] += 1

            #is_nonempty = ((state >> action) & 1) == 1 # only worked with base 2, since it's a bit shift
            # Do a "bit shift", really a floor division then modulo, in base U instead of base 2
            is_nonempty = ( (state // (BUFFER_SIZE_U + 1)**action) % (BUFFER_SIZE_U + 1)) != 0 
            if(is_nonempty):
                q[state, action] = ((n[state, action])*(q[state, action]) + G[k]) / (n[state, action] + 1)

            # already did this elsewhere
            # else:
            #     q[state, action] = np.inf

            seen.add((state, action))

    ################################
    # EXTREMELY INEFFICIENT! DO NOT DO THIS!
    # for loop of O(U^N), ridiculously bad for large U
    ####################################

    # # # NOTE: Do the "q[state, action] = np.inf" manually for all invalid places
    # # # This is so that if you haven't visited every state in the episode, then the code does not break.
    # for state in range((BUFFER_SIZE_U + 1)**N_queue): # 0 through U^N-1
    #     for action in range(N_queue):
    #         is_empty = ( (state // (BUFFER_SIZE_U + 1)**action) % (BUFFER_SIZE_U + 1)) == 0 
    #         if (is_empty):
    #             q[state, action] = np.inf
    
    ####################################
    # Step 6
    ####################################
    # for state in range((BUFFER_SIZE_U + 1)**N_queue):
    #     # EXPLORE
    #     if np.random.rand() < epsilon/(np.sqrt(episode_number)+1): # eps_0 / (sqrt(K) + 1)
    #         valid_actions = np.where( np.isfinite(q[state]) & (n[state] > 0))[0] # elementwise and, to avoid numpy ambiguous truth value error for arrays
    #         if len(valid_actions) > 0:
    #             pi[state] = np.random.choice(valid_actions)
    #         else:
    #             pi[state] = 0 # Default for state 000
    #     # EXPLOIT
    #     else:
    #         pi[state] = np.argmin(q[state])


    ####################################
    # Step 6 (Efficient)
    ####################################

    eps_k = epsilon / (np.sqrt(episode_number) + 1)    # eps_0 / (sqrt(K) + 1)

    # EXPLOIT: default for every state. Empty-queue actions are inf, so argmin skips them.
    pi[:] = q.argmin(axis=1)

    # EXPLORE: only the states that drew "explore"
    explore_states = np.flatnonzero(np.random.rand(S_EFFICIENCY) < eps_k)
    if explore_states.size:
        scores = np.random.rand(explore_states.size, N_queue)
        scores[EMPTY_EFFICIENCY[explore_states]] = -1   # infeasible actions can never win
        pi[explore_states] = scores.argmax(axis=1)      # uniform among feasible actions

    return r_k

def worker_pdgrl(i_rho):
    i, rho = i_rho

    # compute lambda from rho
    lambda_current, prob_success_current = compute_lambda_prob_success(rho)

    # run full simulation
    y = compute_ypdgrl(lambda_current, prob_success_current)

    return i, y

def main():
    with open(f"simulation_data_{simulation_start_time}.txt", "w") as file:
        file.write(f"Simulation Data for PDGRL Algorithm {simulation_start_time}\n\n")
        file.write("----------------------------------------------------------------------------\n\n")
        file.write(f"num_episodes = {num_episodes}\n")
        file.write(f"N_queue = {N_queue}\n")
        file.write(f"K_time_slots = {K_time_slots}\n")
        file.write(f"BUFFER_SIZE_U = {BUFFER_SIZE_U}\n")
        file.write(f"C_WEIGHTS = {C_WEIGHTS}\n")
        file.write(f"gamma = {gamma}\n")
        file.write(f"initial_packets = {initial_packets}\n")
        file.write(f"time_slot_length = {time_slot_length}\n")
        file.write(f"num_workers = {num_workers}\n")
        file.write(f"epsilon = {epsilon}\n")
        file.write(f"queue_is_initially_on = {queue_is_initially_on}\n")

        file.write(f"AVG_PROB_SUCCESS = {AVG_PROB_SUCCESS}\n")
        file.write(f"NUMBER_OF_RHO_VALS = {NUMBER_OF_RHO_VALS}\n")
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

    # average of total queue packets (rk) for the latest episode
    y_pdgrl = np.zeros(len(x_axis))

    with ProcessPoolExecutor(max_workers=num_workers) as executor:

        futures = []

        for i, rho in enumerate(x_axis):

            # submit job (DO NOT wait here)
            futures.append(executor.submit(worker_pdgrl, (i, rho)))

        # now collect results as they finish
        for f in tqdm(as_completed(futures), total=len(futures)):

            i, y = f.result()
            y_pdgrl[i] = y
            np.savez(f"checkpoint_{simulation_start_time}.npz", rho=x_axis, y_pdgrl=y_pdgrl, prob_success_array=PREDETERMINED_PROB_SUCCESS_RET, lmbda_array=PREDETERMINED_LAMBDA_RET, index=i)

    np.savez(f'PDGRL_{simulation_start_time}.npz', rho=x_axis, y_pdgrl=y_pdgrl, prob_success_array=PREDETERMINED_PROB_SUCCESS_RET, lmbda_array=PREDETERMINED_LAMBDA_RET)

    df = pd.DataFrame({
        'rho': x_axis,
        'avg tot packets (PDGRL algo)': y_pdgrl,
    })

    with pd.ExcelWriter(f"PDGRL_{simulation_start_time}.xlsx", engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Sheet1', index=False)
        sheet = writer.sheets['Sheet1']
        sheet['C1'] = "p_array"  # write directly to C1
        sheet['C2'] = str(PREDETERMINED_PROB_SUCCESS_RET)
        sheet['D1'] = "lambda_array"
        sheet['D2'] = str(PREDETERMINED_LAMBDA_RET)

if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

