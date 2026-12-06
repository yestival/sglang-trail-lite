# SGLang TRAIL-Lite

`trail-lite` is a scheduling policy for SGLang that moves requests with fewer estimated output tokens remaining toward the front of the queue.

## Scheduling

I added the predictor, queue ordering, and preemption checks. The default predictor estimates output length from the prompt and subtracts the tokens already generated. It caps the result at the request's remaining token budget. [Predictor](python/sglang/srt/managers/trail_predictor.py)

With priority scheduling enabled, the queue sorts by priority first and estimated length second. When SGLang's priority threshold is met, `trail-lite` allows preemption if the queued request has a lower remaining estimate and the running request is still below its cutoff. The cutoff is half the initial estimate, rounded down to a minimum of one token. [Queue ordering and preemption](python/sglang/srt/managers/schedule_policy.py)

## Run

Install from this checkout and replace `MODEL_ID` with a model ID or local path. [SGLang installation guide](https://docs.sglang.io/docs/get-started/install)

```bash
python -m pip install -e ./python
python -m sglang.launch_server --model-path MODEL_ID --schedule-policy trail-lite
```

Set `TRAIL_PREDICTOR_MODEL_PATH` to use a compatible Hugging Face text classifier.

## Test

The tests cover queue ordering, prediction bounds, and scheduler wiring. They run on CPU with pytest. [Test file](test/registered/srt/test_trail_lite_light.py)

```bash
python -X utf8 -m pytest -q test/registered/srt/test_trail_lite_light.py
```

Inspired by [TRAIL (ICLR 2025)](https://arxiv.org/abs/2410.01035). See the [project commit](https://github.com/yestival/sglang-trail-lite/commit/0d88e291dbe434228fd6314212937e8a5d2cfa01), [SGLang base commit](https://github.com/sgl-project/sglang/commit/fec9961a1), and [Apache 2.0 license](LICENSE).
