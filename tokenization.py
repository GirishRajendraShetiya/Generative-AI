import tiktoken  # created by OpenAI for tokenization and de-tokenization

encoder = tiktoken.encoding_for_model("gpt-4o")

input_text = "I am Girish Shetiya"
tokens = encoder.encode(input_text)
print("Tokens: ", tokens)

decoded_text = encoder.decode(tokens)
print("Decoded: ", decoded_text)
