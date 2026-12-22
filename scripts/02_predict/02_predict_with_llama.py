from datetime import datetime
import pandas as pd
import requests
import time

def dates_to_context(row):
    return row["dateOfBirth"] + " geboren, " + row["dateOfDeath"] + " gestorben"

def build_message(task, possible_labels, text):
    return f"Please perform a {task} classification task. Given the sentence, assign a {task} label from ['{"', '".join(possible_labels)}']. Return label only without any other text. Sentence: {text} ... Label:"

def build_contextualized_message(task, possible_labels, text, context):
    return f"Please perform a {task} classification task. Given the context and the sentence, assign a {task} label from ['{"', '".join(possible_labels)}']. Return label only without any other text. Context: {context} ... Sentence: {text} ... Label:"

def chat_with_model(url, token, model, message):
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    data = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful assistant"
            }, {
                "role": "user",
                "content": message
            }
        ],
        "max_tokens": 8,
        "temperature": .5,
        "top_p": .5
    }
    response = requests.post(url, headers=headers, json=data)
    return response.json()

def extract_prediction(response):
    return response["choices"][0]["message"]["content"]



TRAIN_TEST_DATA_PATH = "data/01_train-test"
PREDICTION_DATA_PATH = "data/02_predict"
SETTING = "" # one of ("", "+meta", "+context")

SORTED_LABELS = sorted(["early childhood", "childhood", "adolescence", "early adulthood", "adulthood", "old-age", "NONE"])
TASK = "life stage"

ENDPOINT_URL = "https://chat-ai.academiccloud.de/v1/chat/completions" # TODO: set URL
ENDPOINT_TOKEN = "f53227a717aa1331e65d1f918038f0df" # TODO: set token
ENDPOINT_MODEL_NAME = "meta-llama-3.1-8b-instruct"
RUN_DATE = datetime.now().strftime("%Y%m%d")

# Load test dataset
test_df = pd.read_csv(f"{TRAIN_TEST_DATA_PATH}/moravian_deu_life-stages+meta_test.tsv", sep="\t")

# Predict labels
predicted_df = test_df.iloc[["text"]].copy()
y_predicted = []
for i, row in test_df.iterrows():
    text = row["text"]
    if SETTING == "+meta":
        context = dates_to_context(row)
        message = build_contextualized_message(TASK, SORTED_LABELS, text, context)
    elif SETTING == "+context":
        context = row["context"]
        message = build_contextualized_message(TASK, SORTED_LABELS, text, context)
    else:
        message = build_message(TASK, SORTED_LABELS, text)
    print(message)
    output = chat_with_model(ENDPOINT_URL, ENDPOINT_TOKEN, ENDPOINT_MODEL_NAME, message)
    try:
        prediction = str(extract_prediction(output)).replace("\n", " ")
        y_predicted.append(prediction)
    except:
        y_predicted.append("\t".join(["", str(output).replace("\n", " ")]))
    time.sleep(2)
predicted_df["label"] = y_predicted

predicted_df.to_csv(f"{PREDICTION_DATA_PATH}/moravian_deu_life-stages{SETTING}_test_llama-3-1-8B_{RUN_DATE}.tsv", sep="\t", index=False)