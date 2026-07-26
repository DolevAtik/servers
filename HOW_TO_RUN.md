# איך מריצים את המחברות 01 / 02 / 03 / 05 על מחשב אחר

מדריך למי שקיבל את הפרויקט הזה ורוצה להריץ אותו אצלו.
כל הפקודות מריצים מתוך תיקיית השורש של הפרויקט (התיקייה שבה יושבות המחברות).

---

## 1. מה צריך לקבל

| מה | גודל | הערה |
|---|---|---|
| קבצי הקוד + המחברות (`*.ipynb`, `*.py`, `pyproject.toml`, `uv.lock`) | קטן | נמצא ב־git |
| תיקיית הדאטה `data_Q1_2026/` | ~12 GB, 90 קבצי CSV יומיים | **לא** ב־git (מופיע ב־`.gitignore`) — צריך להעביר בנפרד |

הדאטה: 90 ימים (Q1 2026), כ־340 אלף שורות ו־197 עמודות בכל יום, סה"כ ~30.5 מיליון שורות
ובהן רק ~1,030 תקלות (`failure = 1`) — כ־11 תקלות ליום בממוצע.

דרך נוחה להעביר הכול מהמחשב המקורי:

```powershell
powershell -File extras\pack_for_hpc.ps1            # יוצר ..\servers_hpc_pack עם קוד + data_Q1_2026
powershell -File extras\pack_for_hpc.ps1 -SkipRawData   # קוד בלבד
```

ואז מעתיקים את התיקייה שנוצרה (USB / Drive / scp).

---

## 2. איפה לשים את תיקיית הדאטה

כל ארבע המחברות מחפשות את הדאטה בסדר הזה:

1. הנתיב הקבוע `C:\Users\User\servers\data_Q1_2026` (המחשב שבו הפרויקט נבנה)
2. אם הנתיב הזה לא קיים — `data_Q1_2026` **ליד המחברות** (כלומר `Path.cwd() / "data_Q1_2026"`)

**הדרך הפשוטה ביותר:** לשים את `data_Q1_2026/` בתוך תיקיית הפרויקט, ליד קבצי ה־`.ipynb`,
ואז אין מה לשנות בקוד — הנפילה־לאחור (fallback) תתפוס לבד.

```
servers/
├── 01_Data_Understanding.ipynb
├── 02_Exploratory_Data_Analysis.ipynb
├── 03_Data_Preprocessing.ipynb
├── 05_Deep_Neural_Network_PyTorch.ipynb
├── prepare_training_set.py     ← נדרש למחברת 03
├── extras/                     ← כלי CLI/HPC, לא נדרש למחברות
└── data_Q1_2026/               ← לשים כאן
    ├── 2026-01-01.csv
    └── ...
```

> חשוב: `Path.cwd()` בג'ופיטר הוא התיקייה שממנה **הופעל** השרת. תמיד להפעיל את
> `jupyter lab` מתוך תיקיית הפרויקט, לא מתיקייה אחרת.

### אם הדאטה נמצא במקום אחר (למשל דיסק חיצוני)

לשנות שורה אחת בכל מחברת, בתא הקונפיגורציה בראש המחברת:

| מחברת | המשתנה | הערך |
|---|---|---|
| `01_Data_Understanding.ipynb` | `DATA_DIR` | `Path(r"D:\...\data_Q1_2026")` |
| `02_Exploratory_Data_Analysis.ipynb` | `DATA_PATH` | `Path(r"D:\...\data_Q1_2026")` |
| `03_Data_Preprocessing.ipynb` | `DATA_DIR` | `Path(r"D:\...\data_Q1_2026")` |
| `05_Deep_Neural_Network_PyTorch.ipynb` | `DATA_PATH` | `Path(r"D:\...\data_Q1_2026")` |

בלינוקס/מק פשוט `Path("/home/you/data_Q1_2026")` (בלי ה־`r"..."`).

---

## 3. התקנת הסביבה

הפרויקט עובד עם [uv](https://docs.astral.sh/uv/) ו־Python 3.13.

```bash
# התקנת uv (פעם אחת)
# Windows PowerShell:
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
# Linux / macOS:
curl -LsSf https://astral.sh/uv/install.sh | sh

# יצירת הסביבה מתוך uv.lock
uv sync

# הרצת ג'ופיטר בתוך הסביבה
uv run jupyter lab
```

**שים לב לקובץ `.env`** (רלוונטי רק אם העתקת את התיקייה כולה ולא משכת מ־git —
הוא ב־`.gitignore`)**:** הוא מכיל `UV_PROJECT_ENVIRONMENT=C:\Users\User\.venvs\servers`,
נתיב שקיים רק במחשב המקורי. במחשב אחר — למחוק את הקובץ `.env` (או את השורה הזאת)
לפני `uv sync`, אחרת הסביבה תיווצר בנתיב מוזר או שההתקנה תיכשל.

בג'ופיטר לבחור את הקרנל של הפרויקט (מגיע עם `ipykernel` שמותקן ב־`uv sync`).
אם מעדיפים להריץ בלי `uv`: `pip install -r` שקול לתלויות שב־`pyproject.toml`, Python ≥ 3.13.

---

## 4. סדר ההרצה ומה כל מחברת צריכה

הרץ לפי הסדר. 05 תלויה בתוצרים של 03.

### 01 — Data Understanding
קוראת **קובץ יומי אחד** מתוך `data_Q1_2026/` (ברירת מחדל: היום הראשון).
- זמן: עשרות שניות עד ~2 דקות (פרסינג CSV של 133MB עם 197 עמודות).
- זיכרון: ~0.6–1.5 GB.
- כפתורים בתא הקונפיגורציה: `FIRST_DAY` (איזה יום), `LOAD_DAYS` (כמה ימים לשרשר).
  כל יום נוסף ≈ 0.6 GB RAM — לא להעלות ל־90.

### 02 — Exploratory Data Analysis
מקבלת את **התיקייה כולה** ומצרפת את הקבצים האחרונים עד תקציב של `MAX_LOAD_BYTES`
(ברירת מחדל 300MB ≈ 2 ימים ≈ 680 אלף שורות). מוסיפה עמודת `source_file` כדי לדעת
מאיזה יום הגיעה כל שורה.
- להגדיל/להקטין לפי ה־RAM: `MAX_LOAD_BYTES = 300 * 1024**2`.

### 03 — Data Preprocessing
כאן יש עניין חשוב: אי אפשר לטעון 12 GB ל־pandas, וגם אם היה אפשר — יחס התקלות
(1,030 מתוך 30.5 מיליון) הופך אימון על יום בודד לחסר משמעות. לכן ברירת המחדל היא
**התמצית המאוזנת** ש־`prepare_training_set.py` בונה **מתוך אותה תיקייה בדיוק**
(כל התקלות + דגימת שורות תקינות):

```bash
uv run prepare_training_set.py --src "C:\path\to\data_Q1_2026"
# יוצר data/training_reduced.parquet (~2.5MB). קורא את 90 הימים דרך DuckDB בזרימה,
# בלי להעמיס אותם לזיכרון. לוקח כמה דקות.
```

אחר כך מריצים את מחברת 03. אם `data/training_reduced.parquet` חסר — המחברת תיפול
עם הודעה שמכילה בדיוק את הפקודה למעלה.

- לקריאה ישירה של CSV גולמי מהתיקייה (לבדיקה בלבד, לא לאימון): `LOAD_RAW_DAYS = 1`
  (או N ימים) בתא הקונפיגורציה — יקרא N קבצים יומיים ישירות מ־`DATA_DIR`.
- תוצרים: `artifacts/preprocessed_data.joblib` (train/val/test), `preprocessing_pipeline.pkl`,
  `feature_names.pkl`, `preprocessing_metadata.pkl`.

### 05 — Deep Neural Network (PyTorch)
`DATA_PATH` מצביע על `data_Q1_2026/`, והמחברת מתרגמת את זה אוטומטית ל־bundle
`artifacts/preprocessed_data.joblib` שמחברת 03 ייצרה מאותה תיקייה.
- **חייבים להריץ קודם את 03** (או את `preprocess.py`), אחרת תתקבל שגיאה מפורשת.
- אם אין GPU — רץ על CPU, פשוט לאט יותר. ל־CUDA:
  `uv pip install torch --index-url https://download.pytorch.org/whl/cu124`
- אם מופיעה אזהרת `synthetic` — סימן שלא נמצא bundle אמיתי; כל המספרים במחברת
  הם על דאטה מדומה. לחזור ל־03.

---

## 5. מסלול חלופי בלי מחברות (CLI)

אותו pipeline בדיוק, נוח יותר למחשב חזק / שרת:

```bash
uv run prepare_training_set.py --src "<path>\data_Q1_2026"          # CSV → parquet
uv run extras/preprocess.py --input data/training_reduced.parquet   # → artifacts/preprocessed_data.joblib
uv run extras/train_dnn.py --data artifacts/preprocessed_data.joblib
# או הכול יחד:
bash extras/run_hpc.sh
```

הסקריפטים האלה יושבים ב־[extras/](extras/README.md) ומריצים אותם מתוך שורש הפרויקט.

---

## 6. תקלות נפוצות

| מה קורה | למה | פתרון |
|---|---|---|
| `FileNotFoundError: Q1 export folder not found` | `data_Q1_2026` לא ליד המחברות ולא בנתיב הקבוע | לשים את התיקייה ליד המחברות או לעדכן `DATA_DIR` / `DATA_PATH` (סעיף 2) |
| `No daily CSVs inside ...` | התיקייה קיימת אך ריקה / ההעתקה לא הסתיימה | לוודא שיש 90 קבצי `*.csv` |
| `data\training_reduced.parquet is missing` (מחברת 03) | לא הורץ `prepare_training_set.py` | להריץ את הפקודה שבסעיף 4 |
| שגיאת bundle / אזהרת `synthetic` (מחברת 05) | מחברת 03 לא הורצה | להריץ 03 עד הסוף |
| `MemoryError` / הקרנל נהרג | נטענו יותר מדי ימים | להקטין `LOAD_DAYS` (01) או `MAX_LOAD_BYTES` (02) |
| הדאטה לא נמצא למרות שהתיקייה קיימת | ג'ופיטר הופעל מתיקייה אחרת | לסגור ולהפעיל `uv run jupyter lab` מתוך תיקיית הפרויקט |
| `uv sync` נכשל / venv בנתיב מוזר | קובץ `.env` מהמחשב המקורי | למחוק את `.env` (סעיף 3) |

---

## 7. צ'ק־ליסט מהיר

1. `data_Q1_2026/` יושבת ליד המחברות (או `DATA_DIR` עודכן)
2. `.env` נמחק
3. `uv sync`
4. `uv run prepare_training_set.py --src "<path>\data_Q1_2026"`
5. `uv run jupyter lab` מתוך תיקיית הפרויקט
6. להריץ 01 → 02 → 03 → 05
