import triton_python_backend_utils as pb_utils
from transformers import DistilBertTokenizer
import numpy as np


class TritonPythonModel:
    def initialize(self, args):
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

    def execute(self, requests):
        responses = []
        for request in requests:
            texts = pb_utils.get_input_tensor_by_name(request, "TEXT").as_numpy()
            texts = [t.decode('utf-8') for t in texts.flatten()]

            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                return_tensors='np'
            )

            print("Triton tokens:", encoded['input_ids'])
            
            input_ids = encoded['input_ids'].astype(np.int64)
            attention_mask = encoded['attention_mask'].astype(np.int64)

            out_0 = pb_utils.Tensor("INPUT_IDS", input_ids)
            out_1 = pb_utils.Tensor("ATTENTION_MASK", attention_mask)
            responses.append(pb_utils.InferenceResponse([out_0, out_1]))
        return responses
