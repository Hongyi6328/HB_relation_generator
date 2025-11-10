import random
from datetime import datetime
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from HB_relation_locality_sensitivity_tester import generate_HB_relations, get_block_id
import pandas


NUM_WORKERS = max(1, cpu_count() - 2)


def sort_by_keys_inplace(A, B, sort_2nd_dim):
    indices = np.argsort(A, kind='stable')
    B[:] = B[indices]
    if sort_2nd_dim:
        B[:] = B[:, indices]


def construct_mm_key(N, M, events_per_node, event_types, config):
    split = bool(config.get("split", False))
    sort = bool(config.get("sort", False))
    count_local_event = bool(config.get("count_local_event", True))
    partition_by_type = config.get("partition_by_type", "Both")

    assert (count_local_event or not split)
    assert (partition_by_type != "OnlyVC" or split)
    assert (partition_by_type in ["OnlyVC", "Both", "Neither"])

    if partition_by_type == "Both":
        if split:
            vector_clock = [[[0 for _ in range(M)] for _ in range(event_types)] for _ in range(N)]
        message_matrix = [[[[0 for _ in range(M)] for _ in range(event_types)] for _ in range(N)] for _ in range(N)]
    elif partition_by_type == "Neither":
        if split:
            vector_clock = [[0 for _ in range(M)] for _ in range(N)]
        message_matrix = [[[0 for _ in range(M)] for _ in range(N)] for _ in range(N)]
    elif partition_by_type == "OnlyVC":
        if split:
            vector_clock = [[[0 for _ in range(M)] for _ in range(event_types)] for _ in range(N)]
        message_matrix = [[[0 for _ in range(M)] for _ in range(N)] for _ in range(N)]

    for node_idx in range(N):
        num_events = len(events_per_node[node_idx])
        for event_idx in range(num_events):
            ev = events_per_node[node_idx][event_idx]
            block_id = get_block_id(event_idx, M)
            if count_local_event:
                if split:
                    if partition_by_type in ["OnlyVC", "Both"]:
                        vector_clock[node_idx][ev.event_type][block_id] += 1
                    else:
                        vector_clock[node_idx][block_id] += 1
                else:
                    if partition_by_type == "Both":
                        message_matrix[node_idx][node_idx][ev.event_type][block_id] += 1
                    else:
                        message_matrix[node_idx][node_idx][block_id] += 1
            if ev.receiver is not None:
                if partition_by_type == "Both":
                    message_matrix[node_idx][ev.receiver.node][ev.event_type][block_id] += 1
                else:
                    message_matrix[node_idx][ev.receiver.node][block_id] += 1

    if split:
        vector_clock = np.array(vector_clock)
    message_matrix = np.array(message_matrix)

    if sort:
        num_events_per_node = [len(events_per_node[node_idx]) for node_idx in range(N)]
        sort_by_keys_inplace(num_events_per_node, message_matrix, True)
        if split:
            sort_by_keys_inplace(num_events_per_node, vector_clock, False)

    return (vector_clock, message_matrix) if split else message_matrix


class SimilarityDecider:

    def __init__(self, similarity_thresholds, split):
        self.similarity_thresholds = similarity_thresholds
        self.split = split

    def decide(self, key1, key2):
        if self.split:
            vector_clock1, message_matrix1 = key1
            vector_clock2, message_matrix2 = key2
            vc_similar = (np.sum(np.abs(vector_clock1 - vector_clock2)) <= self.similarity_thresholds[0])
            mm_similar = (np.sum(np.abs(message_matrix1 - message_matrix2)) <= self.similarity_thresholds[1])
            return vc_similar and mm_similar
        else:
            return np.sum(np.abs(key1 - key2)) <= self.similarity_thresholds


def worker_task(args):
    n, N, M, msg_prob, global_seed, num_runs, event_types, partition_by_type, similarity_proportion, similarity_threshold, similarity_decider, mm_key_config = args
    rng_main = random.Random(global_seed)

    # if partition_by_type == "Both":
    #     total_vc = [[[0 for _ in range(M)] for _ in range(event_types)] for _ in range(N)]
    #     total_mm = [[[[0 for _ in range(M)] for _ in range(event_types)] for _ in range(N)] for _ in range(N)]
    # elif partition_by_type == "Neither":
    #     total_vc = [[0 for _ in range(M)] for _ in range(N)]
    #     total_mm = [[[0 for _ in range(M)] for _ in range(N)] for _ in range(N)]
    # elif partition_by_type == "OnlyVC":
    #     total_vc = [[[0 for _ in range(M)] for _ in range(event_types)] for _ in range(N)]
    #     total_mm = [[[0 for _ in range(M)] for _ in range(N)] for _ in range(N)]
    # total_vc = np.array(total_vc)
    # total_mm = np.array(total_mm)

    vc_mm_list = []
    total_mm_construction_time = 0
    total_mm_comparison_time = 0

    pbar = tqdm(total=num_runs, desc="generations")

    for run in range(num_runs):
        pbar.update()

        events_per_node, _, _ = generate_HB_relations(n, N, M, msg_prob, event_types, rng_main)

        start_time = datetime.now()
        if mm_key_config["split"]:
            vc, mm = construct_mm_key(N, M, events_per_node, event_types, mm_key_config)
        else:
            mm = construct_mm_key(N, M, events_per_node, event_types, mm_key_config)
        total_mm_construction_time += (datetime.now() - start_time).total_seconds()

        # total_vc += vc
        # total_mm += mm

        start_time = datetime.now()
        is_similar_to_existing_state = False
        if mm_key_config["split"]:
            for vc_mm in vc_mm_list:
                if similarity_decider.decide(vc_mm, (vc, mm)):
                    is_similar_to_existing_state = True
                    break
            if not is_similar_to_existing_state:
                vc_mm_list.append((vc, mm))
        else:
            for mm_ in vc_mm_list:
                if similarity_decider.decide(mm_, mm):
                    is_similar_to_existing_state = True
                    break
            if not is_similar_to_existing_state:
                vc_mm_list.append(mm)
        total_mm_comparison_time += (datetime.now() - start_time).total_seconds()

    pbar.close()

    return n, N, M, msg_prob, num_runs, event_types, similarity_proportion, similarity_threshold, mm_key_config, len(vc_mm_list), total_mm_construction_time, total_mm_comparison_time


if __name__ == '__main__':
    n = 5000
    N = 3
    M = 5
    msg_prob = 0.5
    num_runs = 5000
    event_types = 10
    global_seed = datetime.now().microsecond
    similarity_proportion = "NA"
    similarity_threshold = (1500, 1500)

    data_log = []
    tasks = []

    mm_key_config = {
        "split": False,
        "sort": True,
        "count_local_event": True,
        "partition_by_type": "Both"
    }
    metadata = f"""
    mm_key_config: {mm_key_config}

    for n in [1000]:
        for N in [5]:
            for M in [1]:
                for msg_prob in [0.5]:
                    for event_types in [50, 100]:
                        for partition_by_type in ["Both"]:
                            for similarity_threshold in [200, 400, 600, 800]:
    """
    for n in [1000]:
        for N in [5]:
            for M in [2]:
                for msg_prob in [0.2]:
                    for event_types in [16]:
                        for partition_by_type in ["Both"]:
                            for similarity_threshold in [600]:

                                similarity_decider = SimilarityDecider(similarity_threshold, mm_key_config["split"])
                                mm_key_config["count_local_event"] = False
                                tasks.append((n, N, M, msg_prob, global_seed, num_runs, event_types, partition_by_type, similarity_proportion, similarity_threshold, similarity_decider, mm_key_config.copy()))

                                similarity_threshold *= msg_prob
                                similarity_decider = SimilarityDecider(similarity_threshold, mm_key_config["split"])
                                mm_key_config["count_local_event"] = True
                                tasks.append((n, N, M, msg_prob, global_seed, num_runs, event_types, partition_by_type,
                                              similarity_proportion, similarity_threshold, similarity_decider,
                                              mm_key_config.copy()))

    with Pool(processes=NUM_WORKERS) as pool:
        results_iter = pool.imap_unordered(worker_task, tasks)
        for n, N, M, msg_prob, num_runs, event_types, similarity_proportion, similarity_threshold, mm_key_config, num_distinct_states, total_mm_construction_time, total_mm_comparison_time in results_iter:

            data_log.append({
                "n": n,
                "N": N,
                "M": M,
                "msg_prob": msg_prob,
                "num_runs": num_runs,
                "event_types": event_types,

                "similarity_proportion": similarity_proportion,
                # "vc_similarity_proportion": vc_similarity_proportion,
                # "mm_similarity_proportion": mm_similarity_proportion,
                "similarity_threshold": similarity_threshold,
                "num_distinct_states": num_distinct_states,
                "total_mm_construction_time": total_mm_construction_time,
                "total_mm_comparison_time": total_mm_comparison_time,
            } | mm_key_config)

            result = f"""
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^RESULT^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                N={N}
                M={M}
                n={n}
                msg_prob={msg_prob}
                num_runs={num_runs}
                event_types={event_types}
                mm_key_config={mm_key_config}
                
                similarity_proportion={similarity_proportion}                
                similarity_threshold={similarity_threshold}

                num_distinct_states={num_distinct_states}
                total_mm_construction_time={total_mm_construction_time}
                total_mm_comparison_time={total_mm_comparison_time}
                """

            print(result)

    df = pandas.DataFrame(data_log)
    ts = datetime.now().isoformat(timespec="seconds").replace(":", ".")
    filename = f"num_runs={num_runs} - {ts}"
    with open(f"HB_relation_edit_distance_tester_data/{filename}.csv", 'x',
              encoding="utf-8") as f:
        for line in metadata.splitlines():
            f.write(f"# {line}\n")
        df.to_csv(f, index=False)
