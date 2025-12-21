## HW2. Triton

Для инференса была выбрана модель DistilBert

Установка зависимостей
```
pip install -r requirements.txt
```

Экспорт модели в onnx и проверка работы модели
```
python export2onnx.py

Output:
Relative error: 2.9997282e-06
```

Анализ FLOPs и Arithmetic Intensity:
```
python analyze.py

Output:
FLOPs (sequence length = 128): 5.44e+09
Model params: 4.25e+07
Batch 4: 108.68 FLOP/byte
Batch 32: 108.68 FLOP/byte
Batch 128: 108.68 FLOP/byte
Batch 512: 108.68 FLOP/byte
Порог арифметической интенсивности NVIDIA A10: 52.0 FLOP/byte
Из этого следует, что слой Attention ограничен арифметикой
```

### Запуск triton server
Нужно скопировать onnx модель для triton сервера
```
cp model.onnx model_repository/onnx/1
cp model.onnx.data model_repository/onnx/1
```

Запуск triton сервера:
```
docker run --rm -p 8000:8000 -p 8001:8001 -p 8002:8002   -v $PWD/model_repository:/models   --entrypoint bash   nvcr.io/nvidia/tritonserver:25.08-py3   -c "pip install transformers && tritonserver --model-repository=/models"
```

Проверка работы triton сервера и сравнение результата модели с обычным transformers inference
```
python sanity_check.py

Output:

Triton output shape: (2, 32)
Triton output: [[ 0.10155544  0.0219428 ...]]
Torch output shape: (2, 32)
Torch output: [[ 0.10155571  0.02194281 ...]]
Relative error: 3.66377e-06
```

Замер performance (внутри контейнера)

Характеристики машины
CPU: M4 Pro, 14xCPU 
RAM: 16 GB
No GPU, CPU only 

```
$ perf_analyzer -m ensemble --input-data input.json --shape TEXT:1 --concurrency-range 1:16:2 --max-threads 16


Successfully read data for 1 stream/streams with 1000 step/steps.

Inferences/Second vs. Client Average Batch Latency
Concurrency: 1, throughput: 226.803 infer/sec, latency 4394 usec
Concurrency: 3, throughput: 275.44 infer/sec, latency 10878 usec
Concurrency: 5, throughput: 301.434 infer/sec, latency 16572 usec
Concurrency: 7, throughput: 306.912 infer/sec, latency 22793 usec
Concurrency: 9, throughput: 324.036 infer/sec, latency 27755 usec
Concurrency: 11, throughput: 319.262 infer/sec, latency 34434 usec
Concurrency: 13, throughput: 323.154 infer/sec, latency 40203 usec
Concurrency: 15, throughput: 322.359 infer/sec, latency 46511 usec
```
**Вывод:**
- DistilBERT-ensemble на CPU показывает линейный рост throughput до ≈ 9 параллельных запросов, после чего наступает плато.
- Latency растёт почти линейно с concurrency:
c 4.4 мс до 46.5 мс (х10), поскольку запросы начинают стоять в очереди за свободным ядром.