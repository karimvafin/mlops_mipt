import tritonclient.http as httpclient
import numpy as np
from export2onnx import DistilBertWrapper
from transformers import DistilBertTokenizer
import torch


if __name__ == "__main__":
    client = httpclient.InferenceServerClient(url="localhost:8000")

    raw_texts = ["Winter is coming", "Hello, World!"]
    texts = np.array(raw_texts, dtype=object).reshape(1, -1)

    inputs = [httpclient.InferInput("TEXT", texts.shape, "BYTES")]
    inputs[0].set_data_from_numpy(texts)

    outputs = [httpclient.InferRequestedOutput("HEAD_OUTPUT")]

    result = client.infer(model_name="ensemble", inputs=inputs, outputs=outputs)

    triton_output = result.as_numpy("HEAD_OUTPUT")
    print("Triton output shape:", triton_output.shape)
    print("Triton output:", triton_output)

    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    inputs = tokenizer(raw_texts, return_tensors='pt', padding=True, truncation=True)
    input_ids = inputs['input_ids']
    attention_mask = inputs['attention_mask']

    model = DistilBertWrapper()
    model.head.load_state_dict(torch.load("head_weights.pt"))
    model.eval()

    with torch.no_grad():
        torch_output = model(input_ids, attention_mask).numpy()

    print("Torch output shape:", torch_output.shape)
    print("Torch output:", torch_output)

    diff = np.sqrt(np.sum(torch_output - triton_output) ** 2)
    print("Relative error:", diff / np.sqrt(np.sum(torch_output ** 2)))
