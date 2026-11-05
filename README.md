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

scikit-learn
pandas
numpy
matplotlib

4. Project Structure

The repository is organised as follows:

```text
hdb-resale-project/
│
├── .venv/                  # Python virtual environment (local only)
│
├── data/
│   ├── raw/                # Original datasets (local only)
│   └── processed/          # Processed datasets (local only)
│
├── docs/                   # Project documentation (if needed)
│
├── src/
│   └── files.py            # likely where the main python files for models and ETL will reside
│
├── .gitignore              # Files excluded from Git tracking
├── requirements.txt        # Python dependencies
└── README.md               # Project setup instructions
```

Some directories and files may be added as the project develops.

5. Important Notes
- Always activate .venv before running Python scripts or installing packages.
- If new dependencies are introduced, update requirements.txt so all team members can install the same packages.
- Do not commit .venv/, raw datasets, processed datasets, CSV files or generated model artifacts.
- Refer to .gitignore for the files and directories excluded from Git tracking.
- Keep shared feature engineering and dataset splitting consistent across all baseline models.

6. Development Workflow

After the initial project setup commit, all development changes should follow the team's Git workflow:

- Pull the latest changes from main.
- Create a new branch for your changes.
- Make and commit your changes.
- Push your branch to GitHub.
- Open a Pull Request (PR) for review and merging into main.

Do not push <ins>development</ins> changes directly to main.