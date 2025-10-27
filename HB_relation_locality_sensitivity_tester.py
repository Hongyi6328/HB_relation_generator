import random
from datetime import datetime
import hashlib
import numpy as np


COMPARISON_BATCH_SIZE = 20

class Event:
    def __init__(self, node, global_id=-1, receiver=None, sender=None, event_type=0):
        self.global_id = global_id
        self.node = node
        self.receiver = receiver
        self.sender = sender
        self.event_type = event_type

    def __repr__(self):
        return (f"Event(gid={self.global_id}, nid={self.node}, "
                f"receiver={self.receiver}, "
                f"event_type={self.event_type})")


def get_block_id(local_id, M):
    return int(int(local_id % (3 * M)) // 3)


def get_event(N, idx, events_per_node):
    base = 0
    for node_idx in range(N):
        num_events = len(events_per_node[node_idx])
        if base <= idx < base + num_events:
            return events_per_node[node_idx][idx - base], idx - base
        else:
            base += num_events

    assert True, f"No events found for {idx}"


def get_local_event(N, idx, local_events_per_node):
    base = 0
    for node_idx in range(N):
        num_events = len(local_events_per_node[node_idx])
        if base <= idx < base + num_events:
            return list(local_events_per_node[node_idx].keys())[idx - base], idx - base
        else:
            base += num_events

    assert True, f"No events found for {idx}"


def generate_HB_relations(n, N, M, msg_prob=1.0, event_types=3, rng: random.Random=None):
    if rng is None:
        rng = random

    events_per_node = [[] for _ in range(N)]
    local_events_per_node = [{} for _ in range(N)]
    messages = {}

    delimiters = [rng.randrange(-1, n) for _ in range(N - 1)] if N > 1 else []
    delimiters = sorted(delimiters)

    previous_delim = -1

    for node_idx in range(N - 1):
        count = delimiters[node_idx] - previous_delim
        for local_id in range(count):
            event_type = rng.randrange(event_types)
            ev = Event(node=node_idx, receiver=None, sender=None, event_type=event_type)
            events_per_node[node_idx].append(ev)
            local_events_per_node[node_idx][ev] = 1
        previous_delim = delimiters[node_idx]

    last_count = n - 1 - previous_delim
    for local_id in range(last_count):
        event_type = rng.randrange(event_types)
        ev = Event(node=N - 1, receiver=None, sender=None, event_type=event_type)
        events_per_node[N - 1].append(ev)
        local_events_per_node[N - 1][ev] = 1

    num_matchable_events_per_node = [n - len(events_per_node[i]) for i in range(N)]

    for i in range(N):
        for j in range(len(events_per_node[i])):
            if num_matchable_events_per_node[i] == 0:
                continue

            send_event = events_per_node[i][j]
            if send_event.sender is None and send_event.receiver is None and rng.random() <= (msg_prob / 2):

                receive_event_index = rng.randrange(num_matchable_events_per_node[i])
                matched = False

                for k in range(N):
                    if k == i:
                        continue
                    for l in range(len(events_per_node[k])):
                        receive_event = events_per_node[k][l]
                        if receive_event.sender is None and receive_event.receiver is None and receive_event_index == 0:
                            matched = True

                            send_event.receiver = receive_event
                            receive_event.sender = send_event

                            local_events_per_node[i].pop(send_event)
                            local_events_per_node[k].pop(receive_event)

                            messages[(send_event, receive_event)] = 1

                            for m in range(N):
                                if m == i or m == k:
                                    num_matchable_events_per_node[m] -= 1
                                else:
                                    num_matchable_events_per_node[m] -= 2

                            break
                        elif receive_event_index > 0:
                            receive_event_index -= 1

                    if matched:
                        break

    return events_per_node, local_events_per_node, messages


def swap_senders(N, M, events_per_node, local_events_per_node, messages, event_types, rng: random.Random):
    num_messages = len(messages)
    if num_messages < 2:
        return 0

    keys = list(messages.keys())
    key1 = keys[rng.randrange(num_messages)]
    send1, rec1 = key1
    key2 = keys[rng.randrange(num_messages)]
    while key1 == key2:
        key2 = keys[rng.randrange(num_messages)]
    send2, rec2 = key2

    send1.receiver = rec2
    send2.receiver = rec1
    rec1.sender = send2
    rec2.sender = send1

    messages[(send1, rec2)] = 1
    messages[(send2, rec1)] = 1
    messages.pop(key1)
    messages.pop(key2)

    return 1


def switch_message_direction(N, M, events_per_node, local_events_per_node, messages, event_types, rng: random.Random):
    num_messages = len(messages)
    if num_messages < 1:
        return 0

    keys = list(messages.keys())
    key = keys[rng.randrange(num_messages)]
    send, rec = key

    send.receiver = None
    rec.receiver = send
    send.sender = rec
    rec.sender = None

    messages[(rec, send)] = 1
    messages.pop(key)

    return 1


def add_local_event(N, M, events_per_node, local_events_per_node, messages, event_types, rng: random.Random):
    n = sum(len(events_per_node[i]) for i in range(N))

    target_node = -1
    new_event_type = rng.randrange(event_types)
    for i in range(N):
        if len(events_per_node[i]) == 0:
            target_node = i

    if target_node > -1:
        ev = Event(node=target_node, sender=None, receiver=None, event_type=new_event_type)
        events_per_node[target_node].append(ev)
        local_events_per_node[target_node][ev] = 1
    else:
        new_event_id = rng.randrange(n + 1)
        if new_event_id < n:
            shadow_ev, new_local_id = get_event(N, new_event_id, events_per_node)
            target_node = shadow_ev.node
            ev = Event(node=target_node, sender=None, receiver=None, event_type=new_event_type)
            events_per_node[target_node].insert(new_local_id, ev)
            local_events_per_node[target_node][ev] = 1
        else:
            target_node = N - 1
            ev = Event(node=target_node, sender=None, receiver=None, event_type=new_event_type)
            events_per_node[target_node].append(ev)
            local_events_per_node[target_node][ev] = 1

    return 1


def remove_local_event(N, M, events_per_node, local_events_per_node, messages, event_types,
                    rng: random.Random):
    num_local_events = sum([len(local_events_per_node[i]) for i in range(N)])

    target_event_id = rng.randrange(num_local_events)
    target_event, local_id = get_local_event(N, target_event_id, local_events_per_node)
    target_node = target_event.node

    events_per_node[target_node].remove(target_event)
    local_events_per_node[target_node].pop(target_event)

    return 1


def change_event_type(N, M, events_per_node, local_events_per_node, messages, event_types,
                       rng: random.Random):
    n = sum(len(events_per_node[i]) for i in range(N))
    target_event_id = rng.randrange(n)
    target_event, _ = get_event(N, target_event_id, events_per_node)
    target_event.event_type = rng.randrange(event_types)

    return 1


def add_message(N, M, events_per_node, local_events_per_node, messages, event_types,
                       rng: random.Random):
    num_local_events = sum([len(local_events_per_node[i]) for i in range(N)])
    num_matchable_events_per_node = [num_local_events - len(local_events_per_node[i])
                                     if local_events_per_node[i] else 0 for i in range(N)]
    total_num_matchable_events = sum(num_matchable_events_per_node)

    matchable_node = 0
    for i in range(N):
        if num_matchable_events_per_node[i] > 0 and local_events_per_node[i]:
            matchable_node += 1

    if matchable_node < 2:
        return 0

    partial_sum = 0
    prob_table = []
    for i in range(N):
        prob = (num_matchable_events_per_node[i] + partial_sum) / total_num_matchable_events
        prob_table.append(prob)
        partial_sum += num_matchable_events_per_node[i]
    prob_table[N - 1] = 1

    def get_target_node(N, prob_table, rng: random.Random):
        prob = rng.random()
        low = 0
        target_node = -1
        for i in range(N):
            if low <= prob < prob_table[i]:
                target_node = i
                break
            low = prob_table[i]
        return target_node

    target_node1 = get_target_node(N, prob_table, rng)
    target_node2 = get_target_node(N, prob_table, rng)

    while target_node2 == target_node1:
        target_node2 = get_target_node(N, prob_table, rng)

    sender = rng.choice(list(local_events_per_node[target_node1].keys()))
    receiver = rng.choice(list(local_events_per_node[target_node2].keys()))

    local_events_per_node[target_node1].pop(sender)
    local_events_per_node[target_node2].pop(receiver)

    messages[(sender, receiver)] = 1

    sender.receiver = receiver
    receiver.sender = sender

    return 1


def remove_message(N, M, events_per_node, local_events_per_node, messages, event_types,
                       rng: random.Random):
    num_messages = len(messages)
    if num_messages == 0:
        return 0

    keys = list(messages.keys())
    key = keys[rng.randrange(len(keys))]
    sender, receiver = key
    messages.pop(key)

    sender.receiver = None
    receiver.sender = None

    local_events_per_node[sender.node][sender] = 1
    local_events_per_node[receiver.node][receiver] = 1

    return 1


def construct_conhash_key(N, events_per_node, encode_global_id):
    conhash_key = []
    global_id = 0
    for node_idx in range(N):
        num_events = len(events_per_node[node_idx])
        for event_idx in range(num_events):
            ev = events_per_node[node_idx][event_idx]
            ev.global_id = global_id
            global_id += 1
    if encode_global_id:
        for node_idx in range(N):
            num_events = len(events_per_node[node_idx])
            for event_idx in range(num_events):
                ev = events_per_node[node_idx][event_idx]
                conhash_key.append((ev.global_id, ev.node, ev.event_type))
                if ev.receiver is not None:
                    conhash_key.append((ev.global_id, ev.event_type, ev.receiver.global_id, ev.receiver.event_type))
                if event_idx < num_events - 1:
                    conhash_key.append((ev.global_id, ev.global_id + 1))
    else:
        for node_idx in range(N):
            num_events = len(events_per_node[node_idx])
            for event_idx in range(num_events):
                ev = events_per_node[node_idx][event_idx]
                # conhash_key.append((ev.global_id, ev.node, ev.event_type))
                if ev.receiver is not None:
                    conhash_key.append(((ev.event_type, ev.receiver.event_type), (ev.node, ev.receiver.node)))
                if event_idx < num_events - 1:
                    conhash_key.append((ev.event_type, get_event(N, ev.global_id + 1, events_per_node)[0].event_type))
    return conhash_key


def construct_mm_key(N, M, events_per_node, partition_by_type, event_types):
    if partition_by_type:
        message_matrix = [[[[0 for _ in range(M)] for _ in range(event_types)] for _ in range(N)] for _ in range(N)]

        for node_idx in range(N):
            num_events = len(events_per_node[node_idx])
            for event_idx in range(num_events):
                ev = events_per_node[node_idx][event_idx]
                block_id = get_block_id(event_idx, M)
                message_matrix[node_idx][node_idx][ev.event_type][block_id] += 1
                if ev.receiver is not None:
                    message_matrix[node_idx][ev.receiver.node][ev.event_type][block_id] += 1

    else:
        message_matrix = [[[0 for _ in range(M)] for _ in range(N)] for _ in range(N)]

        for node_idx in range(N):
            num_events = len(events_per_node[node_idx])
            for event_idx in range(num_events):
                ev = events_per_node[node_idx][event_idx]
                block_id = get_block_id(event_idx, M)
                message_matrix[node_idx][node_idx][block_id] += 1
                if ev.receiver is not None:
                    message_matrix[node_idx][ev.receiver.node][block_id] += 1
    return message_matrix


def similarity_by_conhash(conhash1, conhash2, num_hashes=100, max_hash=(1 << 64) - 1, rng: random.Random=None):
    seeds = [rng.randint(0, max_hash) for _ in range(num_hashes)]

    equals = 0
    for seed in seeds:
        min_hash_val1 = max_hash
        min_hash_val2 = max_hash
        for t in conhash1:
            h = hash((t, seed)) % max_hash
            if h < min_hash_val1:
                min_hash_val1 = h
        for t in conhash2:
            h = hash((t, seed)) % max_hash
            if h < min_hash_val2:
                min_hash_val2 = h
        if min_hash_val1 == min_hash_val2:
            equals += 1
    return equals


def similarity_by_mm(mm1, mm2):
    # TODO
    return np.sum(np.abs((np.array(mm1) - np.array(mm2))))


def mutate_HB_relation(N, M, events_per_node, local_events_per_node, messages, event_types,
                       mutate_functions, prob_table, times, rng: random.Random):
    count = 0
    while count < times:
        low = 0
        sample = rng.random()
        mutate_function = None
        for i in range(len(prob_table)):
            if low <= sample < prob_table[i]:
                mutate_function = mutate_functions[i]
                break
            low = prob_table[i]

        count += mutate_function(N, M, events_per_node, local_events_per_node, messages, event_types, rng)


def are_similar_by_conhash(score, n, msg_prob, num_hashes, mutate_times):
    return (score / num_hashes) >= (1 - mutate_times / (n + n * msg_prob / 2))


def are_similar_by_mm(score, mutate_times):
    return score <= mutate_times * 1.5


def main(n, N, M, msg_prob, global_seed, num_runs, event_types, num_hashes, partition_by_type, mutate_times, encode_global_id, similarity_test):
    rng_main = random.Random(global_seed)

    mutate_functions = [
        swap_senders,
        switch_message_direction,
        remove_message,
        add_message,
        change_event_type,
        remove_local_event,
        add_local_event,
    ]

    prob_table = [
        0.05,
        0.05,
        0.1,
        0.1,
        0.2,
        0.25,
        0.25,
    ]

    partial_sum = 0
    for i in range(len(prob_table)):
        prob = (prob_table[i] + partial_sum)
        partial_sum += prob_table[i]
        prob_table[i] = prob
    prob_table[len(prob_table) - 1] = 1

    initial_conhash_keys = [None] * COMPARISON_BATCH_SIZE
    final_conhash_keys = [None] * COMPARISON_BATCH_SIZE
    initial_mm_keys = [None] * COMPARISON_BATCH_SIZE
    final_mm_keys = [None] * COMPARISON_BATCH_SIZE

    similar_conhash_count = 0
    similar_mm_count = 0

    total_conhash_score = 0
    total_mm_score = 0

    conhash_comparison_time = 0
    mm_comparison_time = 0

    for batch in range(num_runs // COMPARISON_BATCH_SIZE):
        for idx in range(COMPARISON_BATCH_SIZE):
            events_per_node, local_events_per_node, messages = generate_HB_relations(n, N, M, msg_prob, event_types, rng_main)
            initial_conhash_keys[idx] = construct_conhash_key(N, events_per_node, encode_global_id)
            initial_mm_keys[idx] = construct_mm_key(N, M, events_per_node, partition_by_type=partition_by_type, event_types=event_types)

            mutate_HB_relation(N, M, events_per_node, local_events_per_node, messages, event_types,
                               mutate_functions, prob_table, mutate_times, rng_main)

            final_conhash_keys[idx] = construct_conhash_key(N, events_per_node, encode_global_id)
            final_mm_keys[idx] = construct_mm_key(N, M, events_per_node, partition_by_type=partition_by_type,
                                                    event_types=event_types)

        start_time = datetime.now()
        for idx in range(COMPARISON_BATCH_SIZE):
            sim_score = similarity_by_conhash(initial_conhash_keys[idx], final_conhash_keys[idx], num_hashes, rng=rng_main)
            total_conhash_score += sim_score
            if are_similar_by_conhash(sim_score, n, msg_prob, num_hashes, mutate_times):
                similar_conhash_count += 1
        conhash_comparison_time += (datetime.now() - start_time).total_seconds()

        start_time = datetime.now()
        for idx in range(COMPARISON_BATCH_SIZE):
            sim_score = similarity_by_mm(initial_mm_keys[idx], final_mm_keys[idx])
            total_mm_score += sim_score
            if are_similar_by_mm(sim_score, mutate_times):
                similar_mm_count += 1
        mm_comparison_time += (datetime.now() - start_time).total_seconds()

    result = f"""
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^RESULT^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
N={N}
M={M}
n={n}
msg_prob={msg_prob}
num_runs={num_runs}
event_types={event_types}
num_hashes={num_hashes}
partition_by_type={partition_by_type}
mutate_times={mutate_times}
encode_global_id={encode_global_id}

conhash_comparison_time={conhash_comparison_time}
mm_comparison_time={mm_comparison_time}

similar_conhash_count={similar_conhash_count}/{num_runs}
similar_mm_count={similar_mm_count}/{num_runs}

average_conhash_score={total_conhash_score / num_runs}
average_mm_score={total_mm_score / num_runs}

average_conhash_score_can_pass_similarity_threshold={are_similar_by_conhash(total_conhash_score / num_runs, n, msg_prob, num_hashes, mutate_times)}
average_mm_score_can_pass_similarity_threshold={are_similar_by_mm(total_mm_score / num_runs, mutate_times)}
"""
    print(result)
    if similarity_test:
        filename = "HB_relation_locality_sensitivity_tester_data/similarity_test.txt"
    else:
        filename = "HB_relation_locality_sensitivity_tester_data/unsimilarity_test.txt"
    with open(filename, "a") as f:
        f.write(str(result))


if __name__ == '__main__':
    n = 2000
    N = 3
    M = 1
    msg_prob = 0.5
    num_runs = 200
    event_types = 2000
    num_hashes = 100
    partition_by_type = True
    mutate_times = 0
    encode_global_id = False
    global_seed = datetime.now().microsecond
    similarity_test = True

    # for N in [2, 3, 5]:
    #     for M in [1, 2, 3, ]:
    #         for msg_prob in [0.01, 0.5, 1.0]:
    #             for event_types in [20, 100, 500, 800, 1000, 2000]:
    #                 for mutate_times in [10, 50, 100, 200, 500]:
    #                     main(n, N, M, msg_prob, global_seed, num_runs, event_types, num_hashes, partition_by_type, mutate_times, encode_global_id, similarity_test)

    # for msg_prob in [0.01, 0.5, 1.0]:
    for event_types in [4000]:
        for mutate_times in [300]:
                main(n, N, M, msg_prob, global_seed, num_runs, event_types, num_hashes, partition_by_type, mutate_times, encode_global_id, similarity_test)




