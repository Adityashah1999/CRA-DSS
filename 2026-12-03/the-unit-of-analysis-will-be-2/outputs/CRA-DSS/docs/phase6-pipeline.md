# Phase 6 forecasting pipeline

```mermaid
flowchart TD
    S["8 December 2026 information cutoff"] --> A["Check source release dates, licences and SHA-256"]
    A --> B["2025 UCDP roster and conflict activity"]
    A --> C["2024 World Bank GDP and population and V-Dem indices"]
    B --> D["Join by dated Phase 2 crosswalk"]
    C --> D
    D --> E{"All five features observed?"}
    E -- Yes --> F["Random Forest probability for 2027"]
    E -- No --> G["Unavailable row with input reasons"]
    F --> H["Conditional bootstrap range and same-model TreeSHAP"]
    H --> I["Save provisional forecast and manifest"]
    G --> I
    I --> J["Future evaluation after the UCDP 2027 release"]
```

The 2027 dataset contains predictors and forecast metadata. The observed target will be constructed separately when the annual UCDP release covers 2027. [Phase 6 documentation](phase6.md)
