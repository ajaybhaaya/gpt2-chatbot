from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "./final_model"
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

input_text = "Hello, how are you?"
inputs = tokenizer(input_text, return_tensors="pt")
print("Generating response...")
output = model.generate(**inputs, max_new_tokens=50)

print(tokenizer.decode(output[0], skip_special_tokens=True))