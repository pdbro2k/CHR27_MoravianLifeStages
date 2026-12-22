import pandas as pd

import torch
from transformers import pipeline



def dates_to_context(row):
    return row["dateOfBirth"] + " geboren, " + row["dateOfDeath"] + " gestorben"



DATA_PATH = "data/01_train-test"

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
SEED = 0


# Load train dataset
train_df = pd.read_csv(f"{DATA_PATH}/moravian_deu_life-stages+meta_train.tsv", sep="\t")


# Load translators
en_translator = pipeline("translation_de_to_en", model="Helsinki-NLP/opus-mt-de-en", device=DEVICE)
de_translator = pipeline("translation_en_to_de", model="Helsinki-NLP/opus-mt-en-de", device=DEVICE)


# Augment dataset
augmented_train_df = train_df.copy()
label_counts = augmented_train_df["label"].value_counts()
max_count = max(label_counts)

for label, count in dict(label_counts).items():
    texts = augmented_train_df.loc[augmented_train_df["label"] == label]
    while count < max_count:
        missing_count = max_count - count
        subsample = augmented_train_df.loc[augmented_train_df["label"] == label].sample(min([missing_count, count]), random_state=SEED)
        subsampled_texts = subsample["text"]
        en_translations = [en_translator(x)[0]["translation_text"] for x in subsampled_texts]
        de_translations = [de_translator(x)[0]["translation_text"] for x in en_translations]

        added_train_df = pd.DataFrame({
            "text": de_translations,
            "label": [label] * len(de_translations),
            "dateOfBirth": subsample["dateOfBirth"],
            "dateOfDeath": subsample["dateOfDeath"],
            "context": subsample["context"],
            "orig": subsampled_texts,
            "orig_en": en_translations
        })
        
        augmented_train_df = pd.concat([augmented_train_df, added_train_df])
        label_counts = augmented_train_df["label"].value_counts()
        print(dict(label_counts))
        count = dict(label_counts)[label]

augmented_train_df.to_csv(f"{DATA_PATH}/moravian_deu_life-stages+meta_train+backtranslation.tsv", sep="\t", index=False)


# Derive sentence-only train dataset
augmented_train_df[["text", "label"]].to_csv(f"{DATA_PATH}/moravian_deu_life-stages_train+backtranslation.tsv", sep="\t", index=False)

# Derive +Metadata train dataset
bert_meta_train_df = augmented_train_df.copy()
bert_meta_train_df["text"] = bert_meta_train_df.apply(lambda row: dates_to_context(row) + "[SEP]" + row["text"], axis=1)
bert_meta_train_df[["text", "label"]].to_csv(f"{DATA_PATH}/moravian_deu_life-stages+meta_train-bert+backtranslation.tsv", sep="\t", index=False)

# Derive +Context train dataset
bert_context_train_df = augmented_train_df.copy().fillna("")
bert_context_train_df["text"] = bert_context_train_df.apply(lambda row: row["context"] + "[SEP]" + row["text"], axis=1)
bert_context_train_df[["text", "label"]].to_csv(f"{DATA_PATH}/moravian_deu_life-stages+context_train-bert+backtranslation.tsv", sep="\t", index=False)
