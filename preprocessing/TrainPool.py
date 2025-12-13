import polars as pl

file_path = "./../datasets/train_data.csv"
test_path = "./../datasets/testing_set_from_train.csv"

df = pl.read_csv(file_path)
df_test = pl.read_csv(test_path)

df_filtered = df.filter(df["SN_filter"]==1, df["experiment_type"] == "2A3_MaP", ~df["sequence_id"].is_in(df_test["sequence_id"]))
df_filtered_drop_dups = df_filtered.sort(["sequence_id", "experiment_type", "signal_to_noise"]).unique(subset=["sequence_id", "experiment_type"])

len(df_filtered_drop_dups)
df_filtered_drop_dups.write_csv("./../datasets/training_pool.csv")