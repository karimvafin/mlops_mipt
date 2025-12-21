from transformers import DistilBertModel, DistilBertTokenizer
import torch.nn as nn
import torch
import onnxruntime as ort
import numpy as np


class DistilBertWrapper(nn.Module):
    def __init__(self, model_name='distilbert-base-uncased'):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained(model_name)
        self.head = nn.Linear(768, 32)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        output = outputs.last_hidden_state[:, 0]
        return self.head(output)
    
if __name__ == "__main__":
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    dummy_texts = ["Synthetic data"] * 4
    inputs = tokenizer(dummy_texts, return_tensors='pt', padding=True, truncation=True)
    input_ids = inputs['input_ids']
    attention_mask = inputs['attention_mask']

    model = DistilBertWrapper()
    torch.save(model.head.state_dict(), "head_weights.pt")
    model.eval()

    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        "model.onnx",
        input_names=['INPUT_IDS', 'ATTENTION_MASK'],
        output_names=['HEAD_OUTPUT'],
        dynamic_axes={
            'INPUT_IDS': {0: 'batch_size', 1: 'seq_len'},
            'ATTENTION_MASK': {0: 'batch_size', 1: 'seq_len'},
            'HEAD_OUTPUT': {0: 'batch_size'}
        },
        dynamo=True
    )


    ort_session = ort.InferenceSession("model.onnx")
    ort_inputs = {
        'INPUT_IDS': input_ids.numpy(),
        'ATTENTION_MASK': attention_mask.numpy()
    }

    ort_outputs = ort_session.run(None, ort_inputs)

    with torch.no_grad():
        torch_output = model(input_ids, attention_mask).numpy()

    diff = np.sqrt(np.sum(torch_output - ort_outputs[0]) ** 2)
    print("Relative error:", diff / np.sqrt(np.sum(torch_output ** 2)))
