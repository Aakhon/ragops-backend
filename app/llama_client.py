import boto3
import json
from .config import MODEL_ID, REGION_NAME

client = boto3.client(
    service_name="bedrock-runtime",
    region_name=REGION_NAME
)

def ask_llama(prompt: str) -> str:
    body = {
        "prompt": prompt,
        "max_gen_len": 512,
        "temperature": 0.7,
        "top_p": 0.9
    }

    response = client.invoke_model(
        modelId=MODEL_ID,
        body=json.dumps(body)
    )

    result = json.loads(response["body"].read())
    return result.get("generation", "")
