from thop import profile
from transformers import DistilBertModel
import torch


def attention_intensity(batch_size, sequence_length=128, embedding_dim=768):
    flops_calc_qkv = 6 * batch_size * sequence_length**2 * embedding_dim
    flops_calc_attention = 4 * batch_size * sequence_length * embedding_dim**2
    flops = flops_calc_qkv + flops_calc_attention
    bytes_in_float = 4
    floats_input = batch_size * sequence_length * embedding_dim 
    floats_store_qkv = 3 * batch_size * sequence_length * embedding_dim
    floats_load_qk = 2 * batch_size * sequence_length * embedding_dim
    floats_load_store_mult_qk = 2 * batch_size * sequence_length ** 2
    floats_load_store_softmax_weights = 2 * batch_size * sequence_length ** 2
    floats_calc_weighted_sum = batch_size * sequence_length ** 2 + 2 * batch_size * sequence_length * embedding_dim
    bytes_accessed = (
        floats_input +
        floats_store_qkv +
        floats_load_qk +
        floats_load_store_mult_qk +
        floats_load_store_softmax_weights +
        floats_calc_weighted_sum
    ) * bytes_in_float
    return flops / bytes_accessed


if __name__ == "__main__":
    model = DistilBertModel.from_pretrained('distilbert-base-uncased')
    input_ids = torch.randint(0, 30522, (1, 128))
    attention_mask = torch.ones_like(input_ids)

    flops, params = profile(model, inputs=(input_ids, attention_mask), verbose=False)
    print(f"FLOPs (sequence length = 128): {flops:.2e}")
    print(f"Model params: {params:.2e}")

    intensities = []
    for batch_size in [4, 32, 128, 512]:
        intensity = attention_intensity(batch_size)
        print(f"Batch {batch_size}: {intensity:.2f} FLOP/byte")
        intensities.append(intensity)

    nvidia_a10_max_flops = 31.2 * 10**12 # 31.2 TFLOPS
    nvidia_a10_max_memory_throughput = 600 * 10**9 # 600 Гб/с
    nvidia_a10_intensity_threshold = nvidia_a10_max_flops / nvidia_a10_max_memory_throughput
    print("Порог арифметической интенсивности NVIDIA A10:", nvidia_a10_intensity_threshold, "FLOP/byte")
    print("Из этого следует, что слой Attention ограничен арифметикой")

