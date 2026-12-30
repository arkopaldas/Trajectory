@echo off
setlocal

for %%N in (10 100 1000 10000 100000) do (
    echo Running with MAX_INSTANCES=%%N...
    set "MAX_INSTANCES=%%N"
    python generate.py
)

endlocal
