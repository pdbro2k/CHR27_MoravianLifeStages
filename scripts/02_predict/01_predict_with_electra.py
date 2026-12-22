import pandas as pd
from tqdm import tqdm

import torch
from transformers import pipeline

def get_predictions(classifier, texts, default="NONE"):
    labels = []
    for i, text in tqdm(enumerate(texts), total=len(texts)):
        try:
            labels.append( classifier(text)[0]["label"] )
        except:
            labels.append( default )
            print(f"Could not label text {i}")
    return labels



TRAIN_TEST_DATA_PATH = "data/01_train-test"
PREDICTION_DATA_PATH = "data/02_predict"
SETTING = "" # one of ("", "+meta", "+context")
AUGMENTATION = "" # one of ("", "+backtranslation")

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
FINE_TUNED_MODEL_PATH = "models"
FINE_TUNED_MODEL_NAME = "electra-base-german_moravian_life-stages"



# Load test dataset
setting_suffix = "" if SETTING == "" else "-bert"
test_df = pd.read_csv(f"{TRAIN_TEST_DATA_PATH}/moravian_deu_life-stages{SETTING}_test{setting_suffix}.tsv", sep="\t")

# Load classifier
classifier = pipeline("text-classification", model=f"{FINE_TUNED_MODEL_PATH}/{FINE_TUNED_MODEL_NAME}{SETTING}{AUGMENTATION}", device=DEVICE)

# Predict labels
predicted_df = test_df.iloc[["text"]].copy()
predicted_df["label"] = get_predictions(classifier, predicted_df["text"])
predicted_df.to_csv(f"{PREDICTION_DATA_PATH}/moravian_deu_life-stages{SETTING}_test_ELECTRA.tsv", sep="\t", index=False)