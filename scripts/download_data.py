from datasets import load_dataset


PATH = "data/raw/"

def main():
    data = load_dataset("mteb/emotion")

    print(f"Download in {PATH}emotion_dataset")
    data.save_to_disk(PATH+"emotion_dataset")

    print(f"Download csv in {PATH}")
    data["train"].to_csv(PATH+"train.csv")
    data["test"].to_csv(PATH + "test.csv")
    data["validation"].to_csv(PATH+"val.csv")

    print("Download is successful!!")

if __name__=="__main__":
    main()