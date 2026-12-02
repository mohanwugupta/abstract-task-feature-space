# Real GPU pilot report — FP32 v2

Both frozen source-only 20-outcome pilots passed before full scoring. Raw vectors, token traces, receipts, backend, memory and timing metadata are preserved in the immutable archive. Original tolerances were not relaxed.

| Model | Framing | Max repeat difference | Max single/batch difference | Verdict |
| --- | --- | ---: | ---: | --- |
| skywork_v2_llama8b | P_neutral | 0.0 | 3.242492676e-05 | PASS |
| skywork_v2_llama8b | P_value | 0.0 | 2.348423004e-05 | PASS |
| skywork_v2_qwen8b | P_neutral | 0.0 | 7.450580597e-06 | PASS |
| skywork_v2_qwen8b | P_value | 0.0 | 1.311302185e-05 | PASS |
