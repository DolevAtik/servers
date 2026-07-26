# extras/ — כלים שלא נדרשים לעבודה במחברות

המחברות `01`, `02`, `03`, `05` בשורש הפרויקט לא תלויות בשום דבר בתיקייה הזאת.
מה שכן נדרש להן נשאר בשורש: `prepare_training_set.py` (בונה את
`data/training_reduced.parquet` מתוך `data_Q1_2026/`).

כל הסקריפטים כאן מריצים **מתוך שורש הפרויקט**, עם הקידומת `extras/`.

## מסלול שורת פקודה (מקביל למחברות, נועד למחשב חזק / HPC)

| קובץ | מה זה עושה |
|---|---|
| `preprocess.py` | בדיוק הלוגיקה של מחברת 03: parquet → `artifacts/preprocessed_data.joblib`. `uv run extras/preprocess.py --input data/training_reduced.parquet` |
| `train_dnn.py` | בדיוק הלוגיקה של מחברת 05: אימון `ServerFailureNet` + כתיבת checkpoints ומטריקות. `uv run extras/train_dnn.py --data artifacts/preprocessed_data.joblib` |
| `run_hpc.sh` | מריץ ברצף prepare → preprocess → train. `bash extras/run_hpc.sh` (או `bash extras/run_hpc.sh reduced`) |

## העברה וגיבוי

| קובץ | מה זה עושה |
|---|---|
| `pack_for_hpc.ps1` | אורז קוד + `data_Q1_2026/` לתיקייה אחת להעברה למחשב אחר. `powershell -File extras\pack_for_hpc.ps1` (ראה `HOW_TO_RUN.md`) |
| `sync_to_drive.ps1` | סנכרון חד־כיווני של הפרויקט ל־Google Drive, בלי `.venv`, בלי הדאטה ובלי `.git` |

## ה־pipeline הישן (DuckDB warehouse) — כבר לא בשימוש

לפני המעבר לקריאה ישירה מ־`data_Q1_2026/`, הדאטה נטען דרך מחסן DuckDB.
המחברות כבר לא נוגעות בו, והקובץ `warehouse.duckdb` נמחק (נבנה מחדש בכל הרצה של
`prepare_training_set.py`, שיוצר בסופה view בשם `drive_stats`).

| קובץ | מה זה עושה |
|---|---|
| `ingest.py` | `data/*.csv` → `parquet/` → רישום view ב־`warehouse.duckdb` |
| `q.py` | הרצת SQL על המחסן: `uv run extras/q.py "SELECT count(*) FROM drive_stats"` |
