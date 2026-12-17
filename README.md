# JiuwenRouterV3

Step-level router evaluated on TwinRouterBench dynamic heldout-100. The submitted display name is JiuwenRouterV3 and the original run label is `p19_direct`.

The run resolved 80 of 100 instances. Official locked model cost was $17.799050415, failure penalty was $12, and leaderboard bill was $29.799050415. Mean steps were 67.77. No infrastructure failures were excluded.

The router uses a frozen static-label classifier, online command and observation signals, model-switching hysteresis, and bounded Opus calls.

The evaluation used TwinRouterBench commit `78321f68e4cd1d23640a10fafcc9fd195fa4ac73`, locked model pool, pricing and TTL, 250 steps and $3 locked budget per instance, and 6 workers. DeepSeek, Gemini and Opus went through OpenRouter via a proxy. MiniMax used Yibu. The runtime does not enforce a global spending limit. All agent and evaluation containers used `network_mode=none`. Agent containers activated their testbed Python and mounted a read-only offline wheelhouse. Evaluation containers retained their original environment. The corresponding environment patch is included here. The offline wheelhouse itself is not included, and exact dependency availability must be reconstructed for a fresh end-to-end run.

To re-score the attached archive using the pinned benchmark checkout:

```bash
tar -xzf JiuwenRouterV3-heldout100.tar.gz
python -m miniswerouter.cli score --run-dir run --router-label p19_direct --instance-ids-file data/dynamic/dynamic_heldout100_ids.txt
python -m miniswerouter.cli audit-infra --run-dir run
python -m miniswerouter.cli audit-trace-cost --run-dir run
```

The original model run invoked the following command with a local OpenAI-compatible gateway. `PYTHONPATH` included `router`, the benchmark checkout, and `environment/isolation`. The latter activates `environment/envpatch.py` and expects the two offline wheelhouses described above. Gateway credentials and wheelhouse data are not included.

```bash
python -m miniswerouter.cli run --router-import router19:Router19 \
  --router-label p19_direct --base-url http://127.0.0.1:18452/v1 \
  --output-dir run --workers 6 --max-steps 250 --budget-usd 3 \
  --run-id p19-final-100
```

The archive SHA-256 is `f99039e632c7afebdca5eac8a667c87f88b22b63e016b6d22ea133ec52815693`.
