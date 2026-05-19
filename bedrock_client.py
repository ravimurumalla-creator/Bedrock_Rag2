# bedrock_client.py
import os
import json
from typing import List

import boto3
import numpy as np

bedrock = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
CHAT_MODEL_ID = os.getenv("BEDROCK_CHAT_MODEL", "meta.llama3-8b-instruct-v1:0")

REGION = os.getenv("AWS_REGION", "us-east-1")
EMBED_MODEL_ID = os.getenv("BEDROCK_EMBED_MODEL", "amazon.titan-embed-text-v2:0")

bedrock = boto3.client("bedrock-runtime", region_name=REGION)



def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Call Titan Text Embeddings v2 via Bedrock for a list of texts.
    Some deployments expect a single string per request, so we loop.
    """
    vectors = []

    for t in texts:
        body = {
            "inputText": t
        }

        response = bedrock.invoke_model(
            modelId=EMBED_MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body),
        )

        payload = json.loads(response["body"].read())
        # Titan v2 returns the embedding under "embedding".[web:34][web:96][web:97]
        vec = payload["embedding"]
        vectors.append(vec)

    return np.array(vectors, dtype="float32")



def format_llama_prompt(system_prompt: str, user_message: str) -> str:
    """
    Llama 3 expects an instruction-style prompt with its special tokens.[web:35][web:101][web:107]
    """
    prompt = f"""{system_prompt}\n\n{user_message}"""
    formatted = f"""
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_prompt}
<|eot_id|><|start_header_id|>user<|end_header_id|>
{user_message}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    return formatted.strip()


def chat(system_prompt: str, user_message: str, max_tokens: int = 512, temperature: float = 0.2) -> str:
    prompt = format_llama_prompt(system_prompt, user_message)

    body = {
        "prompt": prompt,
        "max_gen_len": max_tokens,
        "temperature": temperature,
    }

    response = bedrock.invoke_model(
        modelId=CHAT_MODEL_ID,
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body),
    )

    payload = json.loads(response["body"].read())
    # Llama 3 responses are usually under "generation" or similar field per docs/examples.[web:35][web:101][web:107]
    text = payload.get("generation") or payload.get("output_text") or payload["outputs"][0]["text"]
    return text