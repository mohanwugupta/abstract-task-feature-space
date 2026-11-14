# Dependencies

Run installation commands from the repository root.

| File | Environment |
|---|---|
| [requirements-feature-space-pilot.txt](requirements-feature-space-pilot.txt) | Core pilot, scientific source handling and tests |
| [requirements-feature-space-viz.txt](requirements-feature-space-viz.txt) | Core dependencies plus the offline explorer and figure exports |
| [requirements-utility-embedding-inference.lock.txt](requirements-utility-embedding-inference.lock.txt) | Isolated, fully pinned local Sentence Transformers inference |

```bash
.venv/bin/python -m pip install -r requirements/requirements-feature-space-viz.txt
```

The embedding inference environment is separate from the project environment. Follow its [setup and replay guide](../docs/guides/FEATURE_EMBEDDING_PCA_VALIDATION.md).
