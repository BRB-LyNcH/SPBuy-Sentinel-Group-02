# SP-Buy FlatSight Joshua-Zin-Jay
Repository for ST1519 CA1 (AY2627)
Team 3 of DAAA/FT/2B/04


## Install instructions

1. Create a Virtual Environment

A virtual environment keeps project dependencies separate from other Python projects.

Create the environment from the repository root:

```bash
python -m venv .venv
```

2. Activate the Virtual Environment (if needed)

Windows (PowerShell):

```shell
.venv\Scripts\Activate.ps1
```

Windows (Command Prompt):

```bash
.venv\Scripts\activate.bat
```

When activated, your terminal should display (.venv) before the command prompt.


The displayed path should point to the project's .venv directory.

3. Install Dependencies

Ensure the virtual environment is activated before installing packages.

Install all required dependencies from requirements.txt:

```bash
python -m pip install -r requirements.txt
```

The project's required packages are:

numpy
pandas
matplotlib
seaborn
scikit-learn
mlflow
sqlalchemy
pymysql
prefect
python-dotenv
requests==2.34.2

4. Project Structure

The repository is organised as follows:

```text
|-- ./
|   |-- data/
|   |   |-- processed/
|   |   |-- raw/
|   |
|   |-- deploy_mlflow_aws/
|   |
|   |-- notebooks/
|   |-- reports/
|   |   |-- jayden/
|   |   |-- joshua/
|   |
|   |-- src/
|   |   |-- analytics/
|   |   |-- db/
|   |   |-- etl/
|   |   |-- models/
```

Some directories and files may be added as the project develops.

---


5. Running the Pipelines

All commands should be executed from the repository root with the virtual environment activated.

Before running any pipeline, ensure that a .env file is configured with the required environment variables:

- DB_* settings for connecting to the AWS RDS database.
- MLFLOW_TRACKING_URI for connecting to the MLflow tracking server.


5-1. Main ETL Pipeline (New Data → RDS → Model Retraining)

The main ETL pipeline performs the following steps:

Fetches the three input CSV files (customers, orders and labels).
Cleans, transforms and validates the datasets.
Loads the processed data into AWS RDS.
Retrains the two champion models using all available data in RDS.
Logs the retrained models to MLflow.

The target execution time for the pipeline is under 180 seconds.

<b>Option A: Using Prefect</b>

Runs each pipeline stage as a separate Prefect task, allowing execution to be monitored through the Prefect UI.

```bash
python -m src.etl.etl_flow --customers-url <URL> --orders-url <URL> --labels-url <URL>
```


<b>Option B: Without Prefect</b>

Runs the same pipeline stages directly using Python, without Prefect orchestration.

```bash
python -m src.etl.etl_pipeline --customers-url <URL> --orders-url <URL> --labels-url <URL>
```

Available Options (Both Commands):

| Option | Description |
|---|---|
| `--batch-tag etl_02` | Manually specify the batch tag. By default, the tag is derived from the input URLs. |
| `--force` | Allow loading a batch tag that has already been loaded. |
| `--only-retrain` | Skip data ingestion and retrain the champion models using all data in RDS. |
| `--retrain-only`, `--from-rds` | Alternative aliases for `--only-retrain`. |
| `--skip-retrain` | Fetch, transform and load data without retraining models. |
| `--champions joshua:v2_hgb joshua:v3_hgb_tuned` | Manually specify the champion models. By default, MLflow registry aliases are used, falling back to a fixed pair. |
| `--suffix etl_02` | Replay existing files from `data/raw/*_etl_02.csv` instead of downloading new data. |
| `--dry-run` | Validate the pipeline without writing to RDS or MLflow. Available only in `etl_pipeline`. |
| `--strict-budget` | Exit with an error if execution exceeds the time budget. Available only in `etl_pipeline`. |
| `--budget 180` | Set the execution time budget in seconds. Available only in `etl_pipeline`. |
| `--data-dir data/raw` | Specify the directory for downloaded input files. |



<b>Running the Prefect Pipeline Through a Server</b>

To monitor pipeline executions through the Prefect UI, ensure that the Prefect server is running and your `PREFECT_API_URL` is configured. <i>(Although it is set by default.)</i>

For example:

```bash
prefect server start
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
```


Then, trigger a deployment run from another terminal:

```bash
prefect deployment run 'spbuy-etl/spbuy-etl' --param customers_url=<URL> --param orders_url=<URL> --param labels_url=<URL>
```

<b>Running Individual ETL Stages</b>

Each ETL stage can also be executed separately:

```bash
# Fetch input CSV files
python -m src.etl.fetch <customers_url> <orders_url> <labels_url> [--batch-tag etl_02] [--dest-dir data/raw]

# Transform and validate datasets
python -m src.etl.transform --suffix etl_02 [--save] [--data-dir data/raw]

# Load processed data into RDS
python -m src.db.load_rds --source raw --suffix etl_02 --batch-tag etl_02 [--dry-run]

# Retrain champion models
python -m src.retrain_models [--batch-tag etl_02] [--champions joshua:v2_hgb joshua:v3_hgb_tuned] [--all-versions] [--sequential]

# Test RDS reading performance
python -m src.db.read_rds [--modes sequential parallel stream] [--repeat 2]
```

5-2. Individual Analytics Pipelines

Each team member has an individual analytics pipeline implemented as a Prefect flow.

These pipelines read data from AWS RDS by default and generate their respective reports under reports/<name>/.

<b>Starting the Prefect UI (Optional)</b>

For demonstration and monitoring purposes, start the Prefect server:

```bash
prefect server start
```

In another terminal, configure the Prefect API URL (already set by default, skip this part):

```bash
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api


The Prefect UI is accessible at:

http://127.0.0.1:4200
```

Start the Prefect server before running the analytics flows if you want to monitor their execution through the UI.

**Jayden's Analytics**

```bash
# Run once and automatically open the HTML report
python -m src.analytics.jayden_flow

# Run once without opening a browser
python -m src.analytics.jayden_flow --no-open

# Start the scheduled flow (daily at 08:30) with a manual Run option in Prefect UI
python -m src.analytics.jayden_flow --serve

# Specify the report output directory
python -m src.analytics.jayden_flow --output-dir reports/jayden
```

**Zin's Analytics**

```bash
# Run once using data from RDS
python -m src.analytics.zin_flow

# Run using local CSV files (offline mode)
python -m src.analytics.zin_flow --source csv

# Start the scheduled flow (daily at 08:00) with a manual Run option in Prefect UI
python -m src.analytics.zin_flow --serve

# Run directly without Prefect
python -m src.analytics.zin_analytics [--source csv] [--out-dir <folder>]
```

**Joshua's Analytics**

```bash
# Run once using the Prefect flow (refer to the script for available flags)
python -m src.analytics.joshua_flow

# Run directly without Prefect
python -m src.analytics.joshua_analytics [--batch-tag etl_02] [--output-dir reports/joshua]

5-3. Additional Notes
Ensure the .env file contains valid RDS and MLflow connection settings before running pipelines that require these services.
The main ETL pipeline requires valid URLs for all three input CSV files unless using the replay or retraining-only options.
Analytics pipelines use RDS by default, except when explicitly configured to use local CSV files.
Prefect servers must remain running while using the Prefect UI to monitor flow executions.
Generated analytics reports are saved under the respective team member's report directory.
Use the --serve option when you want a flow to remain available for scheduled or manually triggered executions.
```

---

6. Important Notes
- Always activate .venv before running Python scripts or installing packages.
- If new dependencies are introduced, update requirements.txt so all team members can install the same packages.
- Do not commit .venv/, raw datasets, processed datasets, CSV files or generated model artifacts.
- Refer to .gitignore for the files and directories excluded from Git tracking.
- Keep shared feature engineering and dataset splitting consistent across all baseline models.

7. Development Workflow

After the initial project setup commit, all development changes should follow the team's Git workflow:

- Pull the latest changes from main.
- Create a new branch for your changes.
- Make and commit your changes.
- Push your branch to GitHub.
- Open a Pull Request (PR) in Github for review and merging into main.

Do not push <ins>development</ins> changes directly to main.
---