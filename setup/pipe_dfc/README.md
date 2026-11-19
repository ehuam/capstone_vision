pipe_dfc/
├── __init__.py
└── core/
    ├── __init__.py
    ├── contract.py     Contract, Status, HostInfo, ContractRecord
    ├── stage.py        Stage, StageContext, Telemetry
    ├── pipeline.py     Pipeline, ChainError, StageFailed
    ├── scheduler.py    Scheduler
    ├── ledger.py       Ledger
    ├── executor.py     Executor
    └── cli.py          Command, PlanCommand, RunCommand, StatusCommand, ResetCommand, main