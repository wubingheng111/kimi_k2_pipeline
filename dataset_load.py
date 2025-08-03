from datasets import load_dataset, load_from_disk


# # Login using e.g. `huggingface-cli login` to access this dataset
# ds = load_dataset("interstellarninja/hermes_reasoning_tool_use")
# ds.save_to_disk("./hermes_reasoning_tool_use")

ds = load_from_disk("./hermes_reasoning_tool_use")

# feature
print(ds['train'].features)
print(ds['train'][0])