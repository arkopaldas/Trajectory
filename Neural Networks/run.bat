@echo off
setlocal

for %%N in (10 100 1000 10000 100000) do (
    echo Running with DATASET_SIZE=%%N...
    set "DATASET_SIZE=%%N"
    python train_all.py
)

endlocal
