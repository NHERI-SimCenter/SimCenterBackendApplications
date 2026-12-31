# Bringing a UQ application to the SimCenter tools

This is what a program must do to be used as a UQ application in quoFEM, EE-UQ, WE-UQ,
HydroUQ and PBE. It can be in any language. It does not need to know which tool it is used
in, or what the model is: it reads one JSON file, runs a script as many times as it wants,
and writes one JSON file.

**must** and **must not** are requirements, **should** is advice.

| File | Description |
|---|---|
| [common/uq_input.schema.json](common/uq_input.schema.json) | JSON Schema of the parts of the input file a UQ application uses |
| [common/uq_results.schema.json](common/uq_results.schema.json) | JSON Schema of the results file |
| [common/uq_results_helper.py](common/uq_results_helper.py) | Python functions to write the results file (optional) |

## 1. How it is started

    <program> --workflowInput <file> --driverFile <name> --workflowOutput EDP.json --runType runningLocal

e.g.

    python3 .../performUQ/myUQ/myUQ.py --workflowInput /.../tmp.SimCenter/templatedir/sc_scInput.json
        --driverFile sc_driver --workflowOutput EDP.json --runType runningLocal

| Argument | Meaning |
|---|---|
| `--workflowInput` | The input file, section 2. A full path, or a file name in the current directory. |
| `--driverFile` | The name of the script that runs the model once, section 3. |
| `--runType` | `runningLocal`, or `runningRemote`, see section 7. |

The tools also pass `--workflowOutput EDP.json`. It is not used: the outputs are listed in
the input file.

It is started in the directory `templatedir`. The directory above it is the *run directory*,
where the runs are made and the results go, see the figure in section 3.

- **UQ-1** It **must** accept the arguments `--workflowInput`, `--driverFile` and
  `--runType`, and ignore any others, such as `--workflowOutput`, without stopping. It
  **must** use the file names given there, as they are not the same in all
  tools: `scInput.json` and `driver` in quoFEM, `sc_scInput.json` and `sc_driver` in the
  others.

## 2. What it reads

The input file has entries for the whole workflow. A UQ application needs four:

| Entry | Contents |
|---|---|
| `randomVariables` | The inputs of the model: name, distribution and its parameters. |
| `correlationMatrix` | Optional. n x n values in one list, row by row, in the order of `randomVariables`. Not correlated if missing. |
| `EDP` | The outputs of the model, called QoI (quantities of interest) in the SimCenter applications: `name`, and `length`, the number of values (1 if missing). |
| `UQ` | The settings of the method. `uqType` is the type of analysis; the rest is defined by the UQ application. |

```json
{
  "randomVariables": [
    {"name": "E", "distribution": "Normal", "mean": 205, "stdDev": 15},
    {"name": "P", "distribution": "Uniform", "lowerbound": 20, "upperbound": 30}
  ],
  "EDP": [
    {"name": "Node_3_Disp_2", "type": "scalar", "length": 1}
  ],
  "UQ": {
    "uqType": "Forward Propagation",
    "samplingMethodData": {"method": "LHS", "samples": 50, "seed": 949}
  }
}
```

The distributions and the names of their parameters are in the schema.

- **UQ-2** It **must** get the random variables and the outputs from this file, and **must
  not** depend on entries other than these four.
- **UQ-3** If it does not support a distribution, a correlation or a `uqType` in the input,
  it **must** fail with a message that says so (UQ-10), and not ignore it.
- **UQ-4** If it uses random numbers, it **must** have a seed in `UQ`, and the same seed
  **must** give the same results.

## 3. How it runs the model

At the start the input file, the driver and all the files of the model are in `templatedir`.
Each run of the model is made in a directory of its own, `workdir.N`:

```
tmp.SimCenter/                      the run directory
 │
 ├── templatedir/                   MADE BY THE WORKFLOW, the UQ application starts here
 │     scInput.json                   input file   (--workflowInput)
 │     driver                         runs the model once   (--driverFile)
 │     model files
 │        │
 │        │  1. create workdir.N,  2. copy all the files      for N = 1, 2, 3, ...
 │        ▼
 ├── workdir.1/                     MADE BY THE UQ APPLICATION, one for each run
 │     copies of all the files above
 │     params.in      ◄── 3. written by the UQ application: the values for this run
 │        │
 │        ▼
 │     driver             4. started by the UQ application, runs the model
 │        │
 │        ▼
 │     results.out    ──► 5. read by the UQ application: the outputs of this run
 │
 ├── workdir.2/                     the same, with other values
 ├── workdir.3/
 │     ...
 │
 └── uq_results.json                WRITTEN BY THE UQ APPLICATION, from all the runs
```

The names `scInput.json` and `driver` are those in quoFEM (UQ-1).

- **UQ-5** For each run N = 1, 2, 3, ... it **must** do these steps, and run the model in no
  other way:
  1. create the directory `workdir.N` in the run directory, next to `templatedir`
  2. copy all the files in `templatedir` to `workdir.N`
  3. write the values of the random variables for this run to `workdir.N/params.in`
  4. run the driver given by `--driverFile`, with `workdir.N` as the current directory; it
     runs the model and produces `results.out`
  5. read the outputs from `workdir.N/results.out`

`params.in` has the number of random variables, and then a line for each with its name and
value:

    2
    E 191.125
    P 22.9645

`results.out` has the values of the outputs separated by white space, in the order of `EDP`;
an output of length m has m values:

    7.36615

If the model has no value for an output, the driver writes `NaN` for it. That is not a failed
run: the other outputs of the run are used, and this one is `null` in the results file.

- **UQ-6** On Windows it **must** run `<driverFile>.bat`; the argument does not have the `.bat`.
  On other systems the driver is a bash script, and it **must** make it executable.
- **UQ-7** A run that has no `results.out`, or one with the wrong number of values, has
  failed. It **must not** use values from another run in its place.
- **UQ-8** Runs **should** be made in parallel when the method allows it. The results **must
  not** depend on the order in which they finish.

## 4. What it writes

One file with the results, `uq_results.json`. For the input in section 2, with only 4 samples,
it looks like this:

```json
{
    "resultType": "forward",
    "status": {
        "state": "completed"
    },
    "summary": [
        {
            "name": "Node_3_Disp_2",
            "mean": 7.38618,
            "stdDev": 0.186181,
            "skewness": 1.18106,
            "kurtosis": 5.11744
        }
    ],
    "data": {
        "modelRuns": {
            "headings": ["Run #", "E", "P", "Node_3_Disp_2"],
            "numRow": 4,
            "numCol": 4,
            "nrv": 2,
            "data": [
                1, 191.125, 22.9645, 7.36615,
                2, 188.491, 23.7853, 7.64597,
                3, 176.797, 21.9548, 7.20565,
                4, 197.976, 25.5701, 7.32696
            ]
        }
    }
}
```

- `summary` has the answers: `Node_3_Disp_2` has a mean of 7.39 and a standard deviation of 0.19.
- `modelRuns` has a line for each run of the model. Run 1 is the one shown in section 3: `E` and
  `P` are the values in `params.in`, and `Node_3_Disp_2` is the value in `results.out`.
- `numRow` and `numCol` are the size of the table. `nrv` is the number of columns that are
  inputs, here two: `E` and `P`.

The tools show the summary as a table, and `modelRuns` as a table and a chart.

- **UQ-9** It **must** write `uq_results.json` in the run directory, as given by the schema:
  - `resultType`: the type of analysis, e.g. `forward`. If none in the schema fits, it can
    use a name of its own
  - `status`: `completed`, or `failed` and the reason
  - `summary`: the answers, e.g. the mean and stdDev of each output. For `reliability`,
    `probability` is the probability of failure: that the output exceeds the level
  - `data`: the tables with all values, e.g. `modelRuns`; it can add tables of its own. The
    first column is `Run #`, then the inputs, then the outputs. An output of length m > 1 has
    columns `name_1` ... `name_m`. A failed run has `null` for the outputs.

  The backend needs no other file. The workflow makes `response.csv`, the demands for the
  damage and loss assessment in PBE, from the first of these tables that is there:
  `posteriorSamples`, `generatedSamples`, `modelRuns`, `surrogatePredictions`.
- **UQ-10** If the analysis fails it **must** still write the file, with `status.state`
  `failed` and in `status.message` what the user should know. If the model failed, that
  includes what it wrote to `workflow.err` in `workdir.N`. Warnings of an analysis that
  completed also go in `status.message`.
- **UQ-11** It **must not** repeat the settings from the input file in it.
- **UQ-12** It **must** end with exit code 0 if it wrote the file, also for a failed
  analysis. Any other exit code means that the program itself broke.

In Python, `uq_results_helper.py` does most of this:

```python
table = make_table(['Run #', 'E', 'P', 'Node_3_Disp_2'], rows, num_inputs=2)
write_results(run_dir, 'forward', summarize_columns(table, 3), {'modelRuns': table})
```

## 5. How it is added to the backend

- **UQ-13** Its files **must** be in a directory of their own in `modules/performUQ`, with a
  `CMakeLists.txt` that installs them.
- **UQ-14** The only existing files of the backend that change **must** be `modules/performUQ/CMakeLists.txt`
  (one `add_subdirectory`) and `modules/Workflow/WorkflowApplications.json` (the name and
  path, in `UQApplications`).
- **UQ-15** It **must** come with at least one example: a directory with `src/input.json`,
  the model files in `src`, and the expected results in `out/uq_results.json`. In
  `src/input.json`, `Applications.UQ.Application` is the name in `WorkflowApplications.json`.
- **UQ-16** Programs and Python packages it needs that are not already used **must** be
  listed, with their license.

The backend part is finished when this passes, with the backend installed in `applications`:

    python test/testUQ/run_example.py <example directory> --app-dir . --work-dir <any directory>

## 6. How it is added to the tools

To be able to select it in the tools it needs a panel for its settings, in C++ with Qt, in the
repository SimCenterCommon. There is already a panel that shows the results.

- **UQ-17** Its C++ files **must** be in a directory of their own in
  `SimCenterCommon/Workflow/UQ`.
- **UQ-18** It **must** have a settings panel, a subclass of `UQ_Engine`. This writes the `UQ`
  entry of the input file, and in `Applications.UQ.Application` the name in
  `WorkflowApplications.json`, and reads both back.
- **UQ-19** `fixMethod()` in this class **must** return true only for the UQ methods it offers,
  e.g. `Forward Propagation`; it is then listed under those.
- **UQ-20** Its results panel **should** be `UQ_ResultsGeneral`. This shows what is in
  `uq_results.json`: a table of the summary, and a tab with table and chart for each table in
  `data`. If it needs a different summary, e.g. a chart, the panel **must** be a subclass that
  overrides only `createSummary()`, e.g. `UQ_ResultsReliability`. It **must not** read any
  other file.
- **UQ-21** It **must** be registered in `UQ_EngineSelection.h` and `.cpp`, and its files listed
  in `Workflow/Workflow.cmake` and `Workflow/Workflow.pri`. If it does forward propagation, it
  **must** be registered for all tools, not only quoFEM.

## 7. Not covered yet

- R2D. It runs UQ applications for each building, for forward propagation only; this has not
  been checked for an application that only does what is described here.
- `runningRemote`, i.e. jobs at DesignSafe. There the UQ application is only used to prepare
  the job.
- The files with measured data that calibration methods use: each application has its own
  entries for these in `UQ`.
