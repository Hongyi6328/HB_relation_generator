#!/usr/bin/env python3
import hashlib
import math
import random
from datetime import datetime
from typing import List, Tuple, Any, Dict
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import pandas
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')

NUM_WORKERS = cpu_count() - 2
NUM_PHASES = 20
HASH_LENGTH = 64

class Event:
    def __init__(self, global_id: int, local_id: int, node: int, predecessors: List[int], successors: List[int], local_event: bool, receiver = None, event_type = 0):
        self.global_id = global_id
        self.local_id = local_id
        self.node = node
        self.predecessors = predecessors
        self.successors = successors
        self.local_event = local_event
        self.receiver = receiver
        self.event_type = event_type

    def __repr__(self):
        return (f"Event(gid={self.global_id}, nid={self.node}, lid={self.local_id}, pred={self.predecessors},"
                f" succ={self.successors}, local={self.local_event}, receiver={self.receiver}, "
                f"event_type={self.event_type})")


def make_mm_key(vector_clock: List[int], message_matrix: List[List[List[int]]]):
    vc_key = tuple(vector_clock)
    mm_key = tuple(tuple(row for row in (tuple(col) for col in rowi)) for rowi in message_matrix)
    return vc_key, mm_key # TODO
    # return vc_key


def generate_HB_relations(n: int, N: int, M: int, msg_prob: float = 1.0, rng: random.Random = None):
    if rng is None:
        rng = random

    causal_links: List[Tuple[int, int]] = []
    events_per_node: List[List[Event]] = [[] for _ in range(N)]

    delimiters = [rng.randrange(-1, n) for _ in range(N - 1)] if N > 1 else []
    delimiters = sorted(delimiters)

    previous_delim = -1
    event_id = 0

    for node_idx in range(N - 1):
        count = delimiters[node_idx] - previous_delim
        for local_id in range(count):
            successors = [event_id + 1] if local_id < count - 1 else []
            predecessors = [event_id - 1] if local_id > 0 else []
            ev = Event(global_id=event_id, local_id=local_id, node=node_idx, predecessors=predecessors,
                       successors=successors, local_event=True, receiver=None, event_type=0)
            events_per_node[node_idx].append(ev)
            if successors:
                causal_links.append((event_id, event_id + 1))
            event_id += 1
        previous_delim = delimiters[node_idx]

    last_count = n - 1 - previous_delim
    for local_id in range(last_count):
        successors = [event_id + 1] if local_id < last_count - 1 else []
        predecessors = [event_id - 1] if local_id > 0 else []
        ev = Event(global_id=event_id, local_id=local_id, node=N - 1, predecessors=predecessors,
                   successors=successors, local_event=True, receiver=None, event_type=0)
        events_per_node[N - 1].append(ev)
        if successors:
            causal_links.append((event_id, event_id + 1))
        event_id += 1

    vector_clock = [len(events_per_node[i]) for i in range(N)]
    message_matrix = [[[0 for _ in range(M)] for _ in range(N)] for _ in range(N)]

    num_matchable_events_per_node = [n - len(events_per_node[i]) for i in range(N)]
    num_messages = 0

    for i in range(N):
        for j in range(len(events_per_node[i])):
            if num_matchable_events_per_node[i] == 0:
                continue
            if events_per_node[i][j].local_event and rng.random() <= (msg_prob / 2):
                num_messages += 1
                receive_event_index = rng.randrange(0, num_matchable_events_per_node[i])
                send_event_id = events_per_node[i][j].global_id
                matched = False
                for k in range(N):
                    if k == i:
                        continue
                    for l in range(len(events_per_node[k])):
                        if events_per_node[k][l].local_event:
                            if receive_event_index == 0:
                                matched = True
                                events_per_node[k][l].local_event = False
                                events_per_node[i][j].local_event = False
                                receive_event_id = events_per_node[k][l].global_id
                                events_per_node[i][j].successors.append(receive_event_id)
                                causal_links.append((send_event_id, receive_event_id))

                                send_event_block_id = j % M
                                # send_event_block_id = math.floor((j % (M * M)) / M)
                                # receive_event_block_id = math.floor((l % (M * M)) / M) # TODO
                                message_matrix[i][k][send_event_block_id] += 1

                                for m in range(N):
                                    if m == i or m == k:
                                        num_matchable_events_per_node[m] -= 1
                                    else:
                                        num_matchable_events_per_node[m] -= 2

                                break
                            receive_event_index -= 1
                    if matched:
                        break

    causal_links = tuple(causal_links)
    mm_key = make_mm_key(vector_clock, message_matrix)
    return causal_links, mm_key


def stable_conhash(causal_links: Any, seeds: List[int], conhash_len: int, num_hash_functions: int) -> int:
    base_bytes = repr(causal_links).encode("utf-8")
    conhash = 0
    for i in range(num_hash_functions):
        h = hashlib.sha256()
        h.update(base_bytes)
        h.update(str(seeds[i]).encode("utf-8"))
        digest = h.digest()
        chunk = int.from_bytes(digest[-8:], byteorder="big")
        conhash = (conhash << HASH_LENGTH) | (chunk & ((1 << HASH_LENGTH) - 1))

    if conhash_len > 0:
        mask = (1 << conhash_len) - 1
        conhash &= mask
    return conhash


def worker_task(args):
    (task_id, runs, N, M, n, msg_prob, seeds, conhash_len, num_hash_functions, base_seed, mm_only) = args

    rng = random.Random(base_seed + task_id)

    local_conhash_set: Dict[int, Dict] = {}
    local_mm_set: Dict[Tuple, Dict] = {}

    for _ in range(runs):
        causal_links, mm_key = generate_HB_relations(n, N, M, msg_prob=msg_prob, rng=rng)

        if not mm_only:
            conhash = stable_conhash(causal_links, seeds, conhash_len, num_hash_functions)
            item = local_conhash_set.get(conhash)
            if item is None:
                local_conhash_set[conhash] = {
                    "HB_relations": [causal_links],
                }
            elif causal_links not in item["HB_relations"]:
                item["HB_relations"].append(causal_links)

        item = local_mm_set.get(mm_key)
        if item is None:
            local_mm_set[mm_key] = {
                "HB_relations": [causal_links],
            }
        elif causal_links not in item["HB_relations"]:
                item["HB_relations"].append(causal_links)
    return local_conhash_set, local_mm_set, runs


def merge_sets(merged: Dict, incoming: Dict):
    local_collisions, local_max_collisions, local_collided_bins = 0, 1, 0
    for key, inc_item in incoming.items():
        if key not in merged:
            merged[key] = {"HB_relations": list(inc_item["HB_relations"])}
        else:
            exist = merged[key]
            for rel in inc_item["HB_relations"]:
                if rel not in exist["HB_relations"]:
                    exist["HB_relations"].append(rel)
                    local_collisions += 1
                    local_max_collisions = max(local_max_collisions, len(exist["HB_relations"]))
                    local_collided_bins += 1
    return local_collisions, local_max_collisions, local_collided_bins


def main(N, M, n, msg_prob, global_seed, num_runs, chunk_size, mm_only, show_plots, print_phase_report):
    conhash_len = round((N * N * M - N * (M - 1)) * math.log2(max(2, n)))
    num_hash_functions = math.ceil(conhash_len / HASH_LENGTH) if conhash_len > 0 else 1

    rng_main = random.Random(global_seed)
    seeds = [rng_main.getrandbits(HASH_LENGTH) for _ in range(num_hash_functions)]

    tasks = []
    remaining = num_runs
    task_id = 0
    while remaining > 0:
        runs_for_task = min(chunk_size, remaining)
        tasks.append((task_id, runs_for_task, N, M, n, msg_prob, seeds, conhash_len, num_hash_functions, global_seed, mm_only))
        remaining -= runs_for_task
        task_id += 1

    merged_conhash_set: Dict[int, Dict] = {}
    merged_mm_set: Dict[Tuple, Dict] = {}
    completed_runs = 0

    total_conhash_collisions = 0
    total_mm_collisions = 0
    conhash_collided_bins = 0
    mm_collided_bins = 0
    max_conhash_collisions = 1
    max_mm_collisions = 1

    print(
        f"Starting parallel run: num_processes={NUM_WORKERS}, total_runs={num_runs}, runs_per_process={num_runs / NUM_WORKERS}")
    start_time = datetime.now()

    current_phase = 1
    data_log = []

    with Pool(processes=NUM_WORKERS) as pool:
        results_iter = pool.imap_unordered(worker_task, tasks)

        pbar = tqdm(total=num_runs, desc="generations")

        for local_conhash_set, local_mm_set, runs_done in results_iter:

            if not mm_only:
                local_collisions, local_max_collisions, local_collided_bins = merge_sets(merged_conhash_set, local_conhash_set)
                total_conhash_collisions += local_collisions
                max_conhash_collisions = max(max_conhash_collisions, local_max_collisions)
                conhash_collided_bins += local_collided_bins

            local_collisions, local_max_collisions, local_collided_bins = merge_sets(merged_mm_set, local_mm_set)
            total_mm_collisions += local_collisions
            max_mm_collisions = max(max_mm_collisions, local_max_collisions)
            mm_collided_bins += local_collided_bins

            completed_runs += runs_done

            if completed_runs >= current_phase * num_runs // NUM_PHASES:
                if print_phase_report:
                    phase_report = f"""
    ------PHASE RESULT------
    distinct_conhash_values = {len(merged_conhash_set)}
    distinct_mm_values = {len(merged_mm_set)}
    
    # totals:
    total_conhash_collisions = {total_conhash_collisions}
    total_mm_collisions = {total_mm_collisions}
    max_conhash_collisions = {max_conhash_collisions}
    max_mm_collisions = {max_mm_collisions}
    conhash_collided_bins = {conhash_collided_bins}
    mm_collided_bins = {mm_collided_bins}
                        """
                    print(phase_report)

                data_log.append({
                    "completed_runs": completed_runs,
                    "distinct_conhash_values": len(merged_conhash_set),
                    "distinct_mm_values": len(merged_mm_set),
                    "total_conhash_collisions": total_conhash_collisions,
                    "total_mm_collisions": total_mm_collisions,
                    "max_conhash_collisions": max_conhash_collisions,
                    "max_mm_collisions": max_mm_collisions,
                    "conhash_collided_bins": conhash_collided_bins,
                    "mm_collided_bins": mm_collided_bins,
                    "time_taken": (datetime.now() - start_time).total_seconds()
                })
                current_phase += 1

            pbar.update(runs_done)

        pbar.close()

    end_time = datetime.now()

    report = f"""
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^RESULT^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
N = {N}
M = {M}
n = {n}
msg_prob = {msg_prob}
num_runs = {num_runs}
num_processes = {NUM_WORKERS}
mm_only = {mm_only}

conhash_len = {conhash_len}
conhash_hash_functions = {num_hash_functions}

distinct_conhash_values = {len(merged_conhash_set)}
distinct_mm_values = {len(merged_mm_set)}

# totals:
total_conhash_collisions = {total_conhash_collisions}
total_mm_collisions = {total_mm_collisions}
max_conhash_collisions = {max_conhash_collisions}
max_mm_collisions = {max_mm_collisions}
conhash_collided_bins = {conhash_collided_bins}
mm_collided_bins = {mm_collided_bins}

#performance
time_taken = {(end_time - start_time).total_seconds()}
    """

    print(report)

    print("Done.")

    metadata = {
        "N": N,
        "M": M,
        "n": n,
        "msg_prob": msg_prob,
        "num_runs": num_runs,
        "num_processes": NUM_WORKERS,
        "conhash_len": conhash_len,
        "conhash_hash_functions": num_hash_functions,
    }
    df = pandas.DataFrame(data_log)
    ts = datetime.now().isoformat(timespec="seconds").replace(":", ".")
    filename = f"N={N}, M={M}, n={n}, msg_prob={msg_prob}, runs={num_runs} - {ts}"
    with open(f"HB_relation_collision_tester_random_data/{filename}.csv", 'x', encoding="utf-8") as f:
        for key, val in metadata.items():
            f.write(f"# {key}: {val}\n")
        df.to_csv(f, index=False)

    if mm_only:
        fig, axes = plt.subplots(3, 1, figsize=(6, 8))  # width=6, height=8 inches

        sns.lineplot(x="completed_runs", y="total_mm_collisions", data=df, ax=axes[0], color="green")
        axes[0].set_title("total_mm_collisions")

        sns.lineplot(x="completed_runs", y="max_mm_collisions", data=df, ax=axes[1], color="green")
        axes[1].set_title("max_mm_collisions")

        sns.lineplot(x="completed_runs", y="mm_collided_bins", data=df, ax=axes[2], color="green")
        axes[2].set_title("mm_collided_bins")

    else:
        fig, axes = plt.subplots(3, 2, figsize=(6, 8))  # width=6, height=8 inches

        sns.lineplot(x="completed_runs", y="total_conhash_collisions", data=df, ax=axes[0][0], color="blue")
        axes[0][0].set_title("total_conhash_collisions")

        sns.lineplot(x="completed_runs", y="total_mm_collisions", data=df, ax=axes[0][1], color="green")
        axes[0][1].set_title("total_mm_collisions")

        sns.lineplot(x="completed_runs", y="max_conhash_collisions", data=df, ax=axes[1][0], color="blue")
        axes[1][0].set_title("max_conhash_collisions")

        sns.lineplot(x="completed_runs", y="max_mm_collisions", data=df, ax=axes[1][1], color="green")
        axes[1][1].set_title("max_mm_collisions")

        sns.lineplot(x="completed_runs", y="conhash_collided_bins", data=df, ax=axes[2][0], color="blue")
        axes[2][0].set_title("conhash_collided_bins")

        sns.lineplot(x="completed_runs", y="mm_collided_bins", data=df, ax=axes[2][1], color="green")
        axes[2][1].set_title("mm_collided_bins")

    fig.suptitle(f"{filename}\nmm_only={mm_only}, msg_prob={msg_prob}", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(f"HB_relation_collision_tester_random_data/{filename}.png", dpi=300, bbox_inches="tight")
    if show_plots:
        plt.show()

    plt.close(fig)

    print("Saved\n\n")


if __name__ == "__main__":
    # Parameters
    N = 2
    M = 1
    n = 50
    msg_prob = 1.0

    global_seed = datetime.now().microsecond
    num_runs = 100000  # total runs across threads
    chunk_size = 200

    mm_only = True
    show_plots = False
    print_phase_report = False

    # main(N, int(M), n, msg_prob, global_seed, num_runs, chunk_size, mm_only, show_plots, print_phase_report)

    for n in [1000]:
        for N in [2, 3, 5]:
            for M in [1]:
                for msg_prob in [0.01, 0.5, 1]:
                    main(N, M, n, msg_prob, global_seed, num_runs, chunk_size, mm_only, show_plots, print_phase_report)

    print("All done")