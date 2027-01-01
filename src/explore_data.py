from datasets import load_dataset

ds = load_dataset("hotpotqa/hotpot_qa", "distractor")

print("val: ", len(ds["validation"]))
print("train: ", len(ds["train"]))
print(ds["validation"][0]["question"], "->", ds["validation"][0]["answer"])

print(ds["validation"][0])
print(ds["validation"][1])

# If I wanna train the llm to answer 'I don't Know' when there is no context for the question asked
# I should prepare a dataset like ds and delete the important context for each question, and edit the answer with 'I don't know'
