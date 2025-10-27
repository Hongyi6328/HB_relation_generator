import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('HB_relation_edit_distance_tester_data/num_runs=5000 - 2025-10-28T01.41.33.csv', comment="#")

# for n in [500]:
#     for N in [2, 3, 5]:
#         for M in [1, 2, 3, 5, 10]:
#             for msg_prob in [0.01, 0.5, 1.0]:
#                 for event_types in [10, 50, 1000, 4000]:
#                     for partition_by_type in ["Both", "Neither", "OnlyVC"]:
#                         for similarity_proportion in [0.01, 0.1, 0.2, 0.3]:

df_ = df[df['msg_prob'] == 0.5].sort_values(by='num_distinct_states', ascending=True)
# df_ = df.sort_values(by='num_distinct_states')

print(df_.to_string())