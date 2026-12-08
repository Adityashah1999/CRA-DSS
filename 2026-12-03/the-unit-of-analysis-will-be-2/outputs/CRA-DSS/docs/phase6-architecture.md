# Phase 6 forecasting architecture

```mermaid
flowchart LR
    A["Pinned public provider files"] --> B["2027 feature builder"]
    H["Verified Phase 2 country-year panel"] --> C["Fixed Random Forest refit"]
    V["Frozen Phase 3 validation probabilities"] --> D["Chronological validation replay"]
    C --> D
    D --> E["Versioned estimator and preprocessing manifest"]
    B --> F["Inference, country bootstrap and Random Forest TreeSHAP"]
    E --> F
    F --> G["Forecast CSV, SHAP tables and data-quality manifest"]
    G --> I["2027 Experimental Forecast"]
    J["Unchanged historical validation bundle"] --> K["Four retrospective views"]
    K --> L["Streamlit"]
    I --> L
```

The forecast view reads verified tables. Estimator loading and source retrieval belong to the research command. [Phase 6 documentation](phase6.md)
