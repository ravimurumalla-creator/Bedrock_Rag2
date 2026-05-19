from bedrock_client import embed_texts, chat
print(embed_texts(["hello"]).shape)
print(chat("You are helpful.", "Say hi in one sentence."))