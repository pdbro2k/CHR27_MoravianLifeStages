import numpy as np

from datasets import ClassLabel, Features, load_dataset, Value
from sklearn.metrics import accuracy_score, f1_score
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="weighted")
    }

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)


DATA_PATH = "data/01_train-test"
SETTING = "" # one of ("", "+meta", "+context")
AUGMENTATION = "" # one of ("", "+backtranslation")

SORTED_LABELS = ["adolescence", "adulthood", "childhood", "early adulthood", "early childhood", "old-age", "NONE"]

BASE_MODEL = "german-nlp-group/electra-base-german-uncased"
FINE_TUNED_MODEL_PATH = "models"
FINE_TUNED_MODEL_NAME = "electra-base-german_moravian_life-stages"
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
SEED = 0



# Load dataset
setting_suffix = "" if SETTING == "" else "-bert"
data_files = {
    "train": f"{DATA_PATH}/moravian_deu_life-stages{SETTING}_train{setting_suffix}{AUGMENTATION}.tsv", 
    "test": f"{DATA_PATH}/moravian_deu_life-stages{SETTING}_test{setting_suffix}.tsv"
}

features = Features({"text": Value("string"), "label": ClassLabel(names=SORTED_LABELS)})
dataset = load_dataset("csv", data_files=data_files, features=features, delimiter="\t")
print(dataset)


# Load model and tokenizer
id2label = {i: label for i, label in enumerate(SORTED_LABELS)}
label2id = {label: i for i, label in enumerate(SORTED_LABELS)}

model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=len(SORTED_LABELS), id2label=id2label, label2id=label2id)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

# Tokenize dataset
tokenized_datasets = dataset.map(tokenize_function, batched=True)

# Train model
output_dir = f"{FINE_TUNED_MODEL_PATH}/{FINE_TUNED_MODEL_NAME}{SETTING}{AUGMENTATION}"

training_args = TrainingArguments(
    output_dir=output_dir + "_trainer",
    num_train_epochs=3,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    seed=SEED,
    report_to="none"
)

trainer = Trainer(
    model=model,
    processing_class=tokenizer,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.save_model(output_dir)