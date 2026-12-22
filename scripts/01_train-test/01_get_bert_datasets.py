import pandas as pd

def dates_to_context(row):
    return row["dateOfBirth"] + " geboren, " + row["dateOfDeath"] + " gestorben"



DATA_PATH = "data/01_train-test"



# Handle train dataset
train_df = pd.read_csv(f"{DATA_PATH}/moravian_deu_life-stages+meta_train.tsv", sep="\t")

## Derive +Metadata dataset
bert_meta_train_df = train_df.copy()
bert_meta_train_df["text"] = bert_meta_train_df.apply(lambda row: dates_to_context(row) + "[SEP]" + row["text"], axis=1)
bert_meta_train_df[["text", "label"]].to_csv(f"{DATA_PATH}/moravian_deu_life-stages+meta_train-bert.tsv", sep="\t", index=False)

## Derive +Context dataset
bert_context_train_df = train_df.copy().fillna("")
bert_context_train_df["text"] = bert_context_train_df.apply(lambda row: row["context"] + "[SEP]" + row["text"], axis=1)
bert_context_train_df[["text", "label"]].to_csv(f"{DATA_PATH}/moravian_deu_life-stages+context_train-bert.tsv", sep="\t", index=False)



# Handle test dataset
test_df = pd.read_csv(f"{DATA_PATH}/moravian_deu_life-stages+meta_test.tsv", sep="\t")

## Derive +Metadata dataset
bert_meta_test_df = test_df.copy()
bert_meta_test_df["text"] = bert_meta_test_df.apply(lambda row: dates_to_context(row) + "[SEP]" + row["text"], axis=1)
bert_meta_test_df[["text", "label"]].to_csv(f"{DATA_PATH}/moravian_deu_life-stages+meta_test-bert.tsv", sep="\t", index=False)

## Derive +Context dataset
bert_context_test_df = test_df.copy().fillna("")
bert_context_test_df["text"] = bert_context_test_df.apply(lambda row: row["context"] + "[SEP]" + row["text"], axis=1)
bert_context_test_df[["text", "label"]].to_csv(f"{DATA_PATH}/moravian_deu_life-stages+context_test-bert.tsv", sep="\t", index=False)