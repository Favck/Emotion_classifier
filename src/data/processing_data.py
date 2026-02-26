from datasets import load_from_disk
from transformers import AutoTokenizer

data = load_from_disk("data/raw/emotion_dataset")
checkpoint = "distilbert-base-cased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
PATH_PROCESSED = "data/processed/data_processed"

def tokenize_function(example):
    return tokenizer(example["text"], truncation=True)


def tokenizing():
    #Tokenization
    tokenized_data = data.map(tokenize_function, batched=True)
    
    tokenized_data.save_to_disk(PATH_PROCESSED)
    print(f"Tokenazed data save in {PATH_PROCESSED}")

def main():
    tokenizing()


if __name__=="__main__":
    main()