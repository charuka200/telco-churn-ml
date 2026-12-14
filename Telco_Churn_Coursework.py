# %% [markdown]
#    # CM2604 Machine Learning – Telco Customer Churn Prediction
#    **Student:** Charuka Jayasena
#    **Task:** Predict whether a customer will churn

# %%
# Core libraries
import numpy as np                 # numerical arrays and maths
import pandas as pd                # tables
import matplotlib.pyplot as plt    # plotting
import seaborn as sns              # nicer statistical plots
import warnings, os
warnings.filterwarnings('ignore')  # hide non-critical warnings

RANDOM_STATE = 42                  # fixed seed so results are reproducible
np.random.seed(RANDOM_STATE)

sns.set_theme(style='whitegrid', palette='Set2')
os.makedirs('figures', exist_ok=True)   # folder to save charts for the report

print("Setup complete")

# %% [markdown]
# ## 0.1 Load the dataset
# The *Telco Customer Churn* dataset (IBM sample data, also on Kaggle as `blastchar/telco-customer-churn`) contains 7,043 customers and 21 columns. It was downloaded from Kaggle and stored in this repository's data/ folder, so the notebook always uses the same version of the data.

# %%
# Dataset stored in this project's own GitHub repo (data/ folder)
DATA_URL = 'https://raw.githubusercontent.com/charuka200/telco-churn-ml/refs/heads/main/data/WA_Fn-UseC_-Telco-Customer-Churn.csv'

df_raw = pd.read_csv(DATA_URL)   # original data – never modified
df = df_raw.copy()               # working copy used for EDA

print('Shape (rows, columns):', df.shape)
df.head()

# %%
df.info()  # quick overview of the data types and missing values

# %% [markdown]
# # 1. Task 1 – Exploratory Data Analysis
# ### 1.1 Metadata: data types, unique values and missing values

# %%
# Overview of every column: type, number of unique values, missing values, example value
meta = pd.DataFrame({
    'dtype': df.dtypes.astype(str),
    'n_unique': df.nunique(),
    'missing (NaN)': df.isna().sum(),
    'example': df.iloc[0]
})
meta

# %% [markdown]
# `TotalCharges` is stored as text (object) although it should be numeric. Converting it reveals hidden missing values (blank strings), which `isna()` cannot detect.

# %%
# Convert TotalCharges to numbers; blanks become NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

print('Missing TotalCharges after conversion:', df['TotalCharges'].isna().sum())
print('Duplicate rows:', df.duplicated().sum())
print('Duplicate customerIDs:', df['customerID'].duplicated().sum())

# Show the rows with missing TotalCharges
df[df['TotalCharges'].isna()][['customerID', 'tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']]

# %% [markdown]
# ### 1.2 Class distribution (target variable)

# %%
# Count and percentage of each class
counts = df['Churn'].value_counts()
pct = df['Churn'].value_counts(normalize=True) * 100
print(pd.DataFrame({'count': counts, 'percent': pct.round(2)}))

# Bar chart + pie chart side by side
fig, ax = plt.subplots(1, 2, figsize=(10, 4))

sns.countplot(data=df, x='Churn', ax=ax[0])
for c in ax[0].containers:
    ax[0].bar_label(c)                      # write the count on each bar
ax[0].set_title('Churn – class counts')

ax[1].pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90,
          colors=sns.color_palette('Set2'))
ax[1].set_title('Churn – class proportion')

plt.tight_layout()
plt.savefig('figures/01_class_distribution.png', bbox_inches='tight')   # save for the report
plt.show()

# %% [markdown]
# **Insight:** The classes are imbalanced (≈73% No vs ≈27% Yes). Accuracy alone would be misleading: a model that always predicts "No" would already score ≈73%. Therefore we use a stratified train/test split, handle imbalance during training, and compare models mainly on F1, Recall and ROC-AUC.

# %% [markdown]
# ### 1.3 Attribute statistics

# %%
# Summary statistics for the numerical attributes
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
desc = df[num_cols].describe().T
desc['skew'] = df[num_cols].skew()      # >0 = long right tail
desc.round(2)

# %%
# Mean and median of each numeric attribute, split by churn class
df.groupby('Churn')[num_cols].agg(['mean', 'median']).round(2)

# %%
# Value counts for every categorical attribute
cat_cols_eda = [c for c in df.columns if c not in num_cols + ['customerID', 'Churn']]
print(f'{len(cat_cols_eda)} categorical attributes:\n')
for c in cat_cols_eda:
    print(f'{c:18s}', df[c].value_counts().to_dict())

# %% [markdown]
# **Insights:**
# - **tenure** ranges from 0 to 72 months (mean ≈32). Churners have a much lower median tenure (**10 months vs 38**), suggesting customers are most likely to leave early.
# - **MonthlyCharges** ranges from $18 to $119. Churners pay more on average (median **≈$80 vs ≈$64**).
# - **TotalCharges** is right-skewed (skew ≈0.96) and has 11 missing values (tenure = 0 customers). Churners have lower totals (median ≈$704 vs ≈$1,684) because they leave sooner.
# - The 16 categorical attributes have 2–4 categories each. Six service columns include a third value, "No internet service", and `MultipleLines` includes "No phone service". These duplicate information already in `InternetService` and `PhoneService`, so they are merged into "No" during preprocessing.
# - `SeniorCitizen` is stored as 0/1 but is really a category, so it is treated as categorical.

# %% [markdown]
# ### 1.4 Numerical attributes vs churn

# %%
# Top row: distributions (histogram + density curve) for each class
# Bottom row: boxplots comparing churners vs non-churners
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i, col in enumerate(num_cols):
    sns.histplot(data=df, x=col, hue='Churn', kde=True, stat='density',
                 common_norm=False, bins=30, ax=axes[0, i])
    axes[0, i].set_title(f'{col} distribution by churn')

    sns.boxplot(data=df, x='Churn', y=col, ax=axes[1, i])
    axes[1, i].set_title(f'{col} by churn')

plt.tight_layout()
plt.savefig('figures/02_numeric_vs_churn.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# **Insights:**
# - Churners have much **lower tenure** (median ≈10 months vs ≈38): customers are most likely to leave early in their lifetime.
# - Churners pay **higher monthly charges** (median ≈$80 vs ≈$64).
# - `TotalCharges` is strongly right-skewed; churners have lower totals because they leave sooner.

# %% [markdown]
# ### 1.5 Categorical attributes vs churn rate

# %%
# Churn flag: 1 = Yes, 0 = No  →  its mean within a group = churn rate of that group
churn_flag = (df['Churn'] == 'Yes').astype(int)
overall_rate = churn_flag.mean() * 100

fig, axes = plt.subplots(4, 4, figsize=(18, 16))
axes = axes.flatten()

for i, col in enumerate(cat_cols_eda):
    rate = churn_flag.groupby(df[col]).mean().sort_values(ascending=False) * 100
    sns.barplot(x=rate.index.astype(str), y=rate.values, ax=axes[i])
    axes[i].axhline(overall_rate, ls='--', c='red', lw=1)   # overall churn rate (≈26.5%)
    axes[i].set_title(col)
    axes[i].set_ylabel('Churn rate (%)')
    axes[i].set_xlabel('')
    axes[i].tick_params(axis='x', rotation=30)

plt.suptitle('Churn rate per category (red dashed line = overall churn rate)', fontsize=14, y=1.0)
plt.tight_layout()
plt.savefig('figures/03_categorical_churn_rates.png', bbox_inches='tight')
plt.show()

# %%
# Churn % within each category for the strongest drivers
for col in ['Contract', 'InternetService', 'PaymentMethod', 'TechSupport', 'OnlineSecurity', 'SeniorCitizen']:
    print(pd.crosstab(df[col], df['Churn'], normalize='index').mul(100).round(1), '\n')

# %% [markdown]
# **Insights:**
# - **Contract** is the strongest driver: month-to-month customers churn at ≈43% vs ≈11% (one year) and ≈3% (two year).
# - **Fibre-optic** internet users churn most (≈42%) compared with DSL (≈19%) and no internet (≈7%).
# - Customers **without OnlineSecurity or TechSupport** churn ≈42%, about 2.5–3× more than those with them (≈15%).
# - **Electronic-check** payers churn at ≈45%, far above automatic payment methods (≈15–17%). Paperless billing is also linked to higher churn.
# - **Senior citizens** churn more (≈42% vs ≈24%); customers without partners or dependents also churn more.
# - **Gender has almost no effect** (≈27% vs ≈26%). This is relevant to the ethics discussion: the model should not need gender.

# %% [markdown]
# ### 1.6 Tenure groups and contract type

# %%
# Bin tenure (months) into groups – done on a separate copy so df stays unchanged
df_eda = df.copy()
df_eda['TenureGroup'] = pd.cut(df_eda['tenure'], bins=[-1, 12, 24, 48, 60, 72],
                               labels=['0-12', '13-24', '25-48', '49-60', '61-72'])

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))

# Left: churn rate per tenure group
(churn_flag.groupby(df_eda['TenureGroup']).mean() * 100).plot(kind='bar', ax=ax[0], color='#66c2a5')
ax[0].set_title('Churn rate by tenure group (months)')
ax[0].set_ylabel('Churn rate (%)')
ax[0].tick_params(axis='x', rotation=0)

# Right: number of churners vs non-churners per contract type
sns.countplot(data=df, x='Contract', hue='Churn', ax=ax[1])
ax[1].set_title('Contract type vs churn')

plt.tight_layout()
plt.savefig('figures/04_tenure_contract.png', bbox_inches='tight')
plt.show()

# Exact churn % per tenure group
print((churn_flag.groupby(df_eda['TenureGroup']).mean() * 100).round(1))

# %% [markdown]
# **Insight:** Churn falls steadily with tenure – from ≈47% in the first year to ≈7% after five years. Combined with contract type, this shows new customers on month-to-month contracts are the highest-risk group, so retention efforts should focus on the first 12 months and on moving customers to longer contracts.

# %% [markdown]
# ### 1.7 Correlation analysis

# %%
# Pearson correlation between numeric attributes and churn (1 = Yes, 0 = No)
corr_df = df[num_cols].copy()
corr_df['Churn'] = churn_flag

plt.figure(figsize=(6, 4.5))
sns.heatmap(corr_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation – numerical attributes and churn')
plt.tight_layout()
plt.savefig('figures/05_numeric_correlation.png', bbox_inches='tight')
plt.show()

# %%
# One-hot encode all categorical columns so every category gets its own 0/1 column,
# then measure how strongly each one is correlated with churn
enc = pd.get_dummies(df.drop(columns=['customerID', 'Churn']), dtype=int)
enc['TotalCharges'] = enc['TotalCharges'].fillna(0)      # temporary fill, only for this chart
churn_corr = enc.corrwith(churn_flag).sort_values()

plt.figure(figsize=(8, 12))
colors = ['#d73027' if v > 0 else '#4575b4' for v in churn_corr.values]   # red = more churn
plt.barh(churn_corr.index, churn_corr.values, color=colors)
plt.axvline(0, c='black', lw=0.8)
plt.title('Correlation of each (encoded) feature with Churn')
plt.xlabel('Pearson correlation')
plt.tight_layout()
plt.savefig('figures/06_feature_correlation_with_churn.png', bbox_inches='tight')
plt.show()

# %%
# Are the numeric features strongly correlated with EACH OTHER? (multicollinearity)
print(df[num_cols].corr().round(3))

# %% [markdown]
# **Insights:**
# - `tenure` (−0.35) and a two-year contract (−0.30) are the strongest negative correlates of churn – long-term, committed customers rarely leave.
# - Month-to-month contract (+0.41), no OnlineSecurity (+0.34), no TechSupport (+0.34) and fibre-optic internet (+0.31) are the strongest positive correlates.
# - `TotalCharges` is highly correlated with `tenure` (r ≈ 0.83) because it is roughly tenure × MonthlyCharges. This multicollinearity can destabilise Logistic Regression coefficients; regularisation (tuned `C`) helps control it, and it is noted as a limitation.
# - Correlation only captures linear, one-feature-at-a-time relationships, so non-linear models such as Random Forest may find further patterns.

# %% [markdown]
# # 2. Task 2 – Data preprocessing & feature engineering
# 
# | Step | What | Why |
# |---|---|---|
# | 1 | Drop `customerID` | Unique identifier – no predictive information |
# | 2 | Convert `TotalCharges` to numeric; fill the 11 missing values with 0 | Missing only for tenure = 0 customers who have not been billed yet (domain-based imputation) |
# | 3 | Encode target `Churn` Yes/No → 1/0 | Scikit-learn needs a numeric target |
# | 4 | Merge "No internet service" / "No phone service" into "No" | Same meaning; the information is already in `InternetService` / `PhoneService`, so this removes redundant columns |
# | 5 | Recode `SeniorCitizen` 0/1 → No/Yes | It is a category, not a quantity |
# | 6 | Feature engineering: `NumServices`, `AvgMonthlySpend` | EDA showed churners use fewer services and pay more per month |

# %%
data = df_raw.copy()          # start again from the untouched original

# 1. Drop the identifier
data = data.drop(columns=['customerID'])

# 2. Fix TotalCharges: text -> number, fill the 11 blanks (tenure = 0, never billed) with 0
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
data.loc[data['TotalCharges'].isna() & (data['tenure'] == 0), 'TotalCharges'] = 0.0

# 3. Encode the target: Yes -> 1, No -> 0
data['Churn'] = data['Churn'].map({'Yes': 1, 'No': 0})

# 4. Merge redundant categories
service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport',
                'StreamingTV', 'StreamingMovies']
for c in service_cols:
    data[c] = data[c].replace('No internet service', 'No')
data['MultipleLines'] = data['MultipleLines'].replace('No phone service', 'No')

# 5. SeniorCitizen is a category, not a number
data['SeniorCitizen'] = data['SeniorCitizen'].map({1: 'Yes', 0: 'No'})

# 6. Feature engineering
# NumServices: how many services the customer subscribes to (0–8)
data['NumServices'] = ((data[service_cols] == 'Yes').sum(axis=1)
                       + (data['PhoneService'] == 'Yes').astype(int)
                       + (data['InternetService'] != 'No').astype(int))

# AvgMonthlySpend: real average bill over the customer's lifetime
# (for tenure = 0 customers, use their current MonthlyCharges to avoid dividing by 0)
data['AvgMonthlySpend'] = np.where(data['tenure'] > 0,
                                   data['TotalCharges'] / data['tenure'],
                                   data['MonthlyCharges'])

print('Shape:', data.shape)
print('Remaining missing values:', data.isna().sum().sum())
data.head()

# %%
# Do the engineered features differ between churners and non-churners?
data.groupby('Churn')[['NumServices', 'AvgMonthlySpend']].agg(['mean', 'median']).round(2)

# %% [markdown]
# **Insights (engineered features):**
# - **AvgMonthlySpend:** churners average ≈$74 vs ≈$61 for retained customers, matching the EDA finding that churners pay more. However, it is almost identical to `MonthlyCharges` (r ≈ 0.996), so it adds little new information and is largely redundant.
# - **NumServices:** the overall difference is small (mean 3.6 vs 3.8), but the pattern is non-linear. Customers with only 1 service (phone only, no internet) churn least (≈9%), churn peaks at 2 services (≈52%), then falls steadily as more services are added (≈6% with all 8). More services = more "locked in" once a customer has internet.
# - Because of this, a linear model may not capture `NumServices` well, while tree-based models (Random Forest) can. The usefulness of both features is tested later by comparing model performance with and without them.

# %% [markdown]
# ### 2.1 Stratified train/test split
# 80% of the data is used for training and tuning; 20% is held back as an unseen test set used only for the final evaluation. The split is **stratified** so both sets keep the same ≈73/27 class ratio.

# %%
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# %%
# Separate inputs (X) and target (y)
X = data.drop(columns=['Churn'])
y = data['Churn']

numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'NumServices', 'AvgMonthlySpend']
categorical_features = [c for c in X.columns if c not in numeric_features]
print('Numeric    :', numeric_features)
print('Categorical:', categorical_features)

# Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

print(f'\nTrain: {X_train.shape}, churn rate = {y_train.mean():.3f}')
print(f'Test : {X_test.shape}, churn rate = {y_test.mean():.3f}')

# %% [markdown]
# ### 2.2 Encoding and scaling
# - **One-hot encoding** turns each category into its own 0/1 column (avoids implying a false order like Month-to-month < One year < Two year). Binary columns keep one column (`drop='if_binary'`).
# - **Standard scaling** (mean 0, std 1) is applied for **KNN and Logistic Regression only**: KNN measures distances and LR uses regularised gradient-based optimisation, so features on large scales (e.g. TotalCharges up to ~8,700) would dominate. **Random Forest** splits on thresholds, so it does not need scaling.
# - All steps are placed inside a **Pipeline**, so they are fitted on training data only, preventing data leakage into the test set or cross-validation folds.

# %%
# Scaled version -> for KNN and Logistic Regression
preprocess_scaled = ColumnTransformer([
    ('num', Pipeline([('impute', SimpleImputer(strategy='median')),
                      ('scale', StandardScaler())]), numeric_features),
    ('cat', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False),
     categorical_features)
])

# Unscaled version -> for Random Forest
preprocess_tree = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'), numeric_features),
    ('cat', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False),
     categorical_features)
])

# Preview what the models will actually receive (fit on TRAIN only)
Xt = preprocess_scaled.fit(X_train).transform(X_train)
feature_names = preprocess_scaled.get_feature_names_out()
print('Features after encoding:', Xt.shape[1])
pd.DataFrame(Xt, columns=feature_names).head()

# %% [markdown]
# # 3. Experimental setting A – Baseline models
# Each model is trained with **default hyperparameters** and **no imbalance handling**. Performance is measured with 5-fold stratified cross-validation on the training set, then on the held-out test set. This baseline shows how much hyperparameter tuning (setting B) improves each model.

# %%
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# %%
# 5-fold stratified cross-validation: each fold keeps the 73/27 class ratio
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

# Each model = preprocessing + classifier in one pipeline
baseline_models = {
    'KNN': Pipeline([('prep', preprocess_scaled),
                     ('clf', KNeighborsClassifier())]),
    'Logistic Regression': Pipeline([('prep', preprocess_scaled),
                                     ('clf', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]),
    'Random Forest': Pipeline([('prep', preprocess_tree),
                               ('clf', RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))]),
}

def test_metrics(model, X_te, y_te):
    """Return the 5 evaluation metrics on a test set."""
    pred = model.predict(X_te)                 # predicted class (0/1)
    proba = model.predict_proba(X_te)[:, 1]    # predicted probability of churn (for ROC-AUC)
    return {'Accuracy':  accuracy_score(y_te, pred),
            'Precision': precision_score(y_te, pred),
            'Recall':    recall_score(y_te, pred),
            'F1':        f1_score(y_te, pred),
            'ROC-AUC':   roc_auc_score(y_te, proba)}

baseline_cv, baseline_test = {}, {}
for name, pipe in baseline_models.items():
    # Cross-validation on the training set
    cvres = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    baseline_cv[name] = {m: cvres[f'test_{m}'].mean() for m in scoring}
    # Fit on the full training set, evaluate on the unseen test set
    pipe.fit(X_train, y_train)
    baseline_test[name] = test_metrics(pipe, X_test, y_test)

print('Baseline – 5-fold CV mean scores (training set)')
display(pd.DataFrame(baseline_cv).T.round(4))

print('Baseline – held-out TEST set')
baseline_test_df = pd.DataFrame(baseline_test).T.round(4)
display(baseline_test_df)

# %% [markdown]
# **Insight:** All baseline models reach ≈77–80% accuracy, but **recall is only ≈51–56%**: they miss nearly half of the customers who actually churn, because the models favour the majority "No" class. This confirms the EDA finding that accuracy alone is misleading here, and motivates imbalance handling and hyperparameter tuning in setting B.

# %% [markdown]
# # 4. Experimental setting B – Hyperparameter tuning
# - 5-fold **stratified** cross-validation on the training set only.
# - Models are optimised for **F1-score** of the churn class (`refit='f1'`), which balances precision and recall and suits the imbalanced target. ROC-AUC, recall, precision and accuracy are also recorded.
# - **GridSearchCV** (tries every combination) is used for KNN and Logistic Regression, whose search spaces are small. **RandomizedSearchCV** (tries a random sample) is used for Random Forest, whose search space is large.
# 
# ### 4.1 K-Nearest Neighbours
# - `n_neighbors` (k): small k = flexible but sensitive to noise (overfitting); large k = smoother decision boundary.
# - `weights`: every neighbour votes equally (`uniform`) or closer neighbours count more (`distance`).
# - `p`: distance metric – 1 = Manhattan, 2 = Euclidean.
# - **SMOTE** creates synthetic churn examples to balance the classes. KNN has no `class_weight` option, so oversampling is used instead. SMOTE sits inside the pipeline, so it is applied only to the training folds – never to validation or test data.

# %%
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from imblearn.pipeline import Pipeline as ImbPipeline   # pipeline that allows SMOTE inside it
from imblearn.over_sampling import SMOTE
import time

# %%
tune_scoring = ['f1', 'roc_auc', 'recall', 'precision', 'accuracy']
tuned = {}    # will store the tuned search object for each model

knn_pipe = ImbPipeline([
    ('prep', preprocess_scaled),
    ('smote', SMOTE(random_state=RANDOM_STATE)),
    ('clf', KNeighborsClassifier())
])

knn_grid = {
    'smote': [SMOTE(random_state=RANDOM_STATE), 'passthrough'],   # with vs without SMOTE
    'clf__n_neighbors': list(range(3, 52, 4)),                    # 3, 7, 11, ... 51
    'clf__weights': ['uniform', 'distance'],
    'clf__p': [1, 2],
}

t0 = time.time()
knn_search = GridSearchCV(knn_pipe, knn_grid, cv=cv, scoring=tune_scoring, refit='f1', n_jobs=-1)
knn_search.fit(X_train, y_train)
tuned['KNN'] = knn_search

print(f'Done in {time.time() - t0:.1f}s')
print('Best params :', knn_search.best_params_)
print('Best CV F1  :', round(knn_search.best_score_, 4))

# %%
res = pd.DataFrame(knn_search.cv_results_)
res['smote_used'] = res['param_smote'].astype(str).str.startswith('SMOTE')
best = knn_search.best_params_

# Keep the best weights/p setting, and plot F1 and ROC-AUC against k
sub = res[(res['param_clf__weights'] == best['clf__weights']) & (res['param_clf__p'] == best['clf__p'])]

plt.figure(figsize=(8, 4))
for flag, g in sub.groupby('smote_used'):
    label = 'with' if flag else 'without'
    plt.plot(g['param_clf__n_neighbors'], g['mean_test_f1'], marker='o', label=f'F1 ({label} SMOTE)')
    plt.plot(g['param_clf__n_neighbors'], g['mean_test_roc_auc'], marker='s', ls='--', label=f'ROC-AUC ({label} SMOTE)')
plt.xlabel('k (n_neighbors)'); plt.ylabel('Mean CV score'); plt.legend()
plt.title(f"KNN – effect of k (weights={best['clf__weights']}, p={best['clf__p']})")
plt.tight_layout()
plt.savefig('figures/07_knn_k_tuning.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# **Insight:** The best KNN uses a large k (43) with Manhattan distance and SMOTE. A large k smooths the decision boundary, which suits this noisy, high-dimensional one-hot feature space. SMOTE clearly improves F1, confirming that handling class imbalance matters for KNN. CV F1 improved from ≈0.55 (baseline) to ≈0.62.

# %% [markdown]
# ### 4.2 Logistic Regression
# - `C` = inverse of regularisation strength: small C = stronger penalty, simpler model (less overfitting); large C = weaker penalty.
# - `penalty`: **L1** (Lasso) can shrink some coefficients to exactly zero (automatic feature selection); **L2** (Ridge) shrinks all coefficients and handles correlated features (e.g. tenure and TotalCharges) more smoothly.
# - `class_weight='balanced'` gives errors on the minority churn class more weight in the loss function, so the model stops ignoring churners.

# %%
lr_pipe = ImbPipeline([
    ('prep', preprocess_scaled),
    ('clf', LogisticRegression(solver='liblinear', max_iter=2000, random_state=RANDOM_STATE))
])
# 'liblinear' solver supports both L1 and L2 penalties

lr_grid = {
    'clf__C': [0.001, 0.01, 0.1, 0.5, 1, 5, 10, 100],
    'clf__penalty': ['l1', 'l2'],
    'clf__class_weight': [None, 'balanced'],
}

t0 = time.time()
lr_search = GridSearchCV(lr_pipe, lr_grid, cv=cv, scoring=tune_scoring, refit='f1', n_jobs=-1)
lr_search.fit(X_train, y_train)
tuned['Logistic Regression'] = lr_search

print(f'Done in {time.time() - t0:.1f}s')
print('Best params :', lr_search.best_params_)
print('Best CV F1  :', round(lr_search.best_score_, 4))

# %%
res = pd.DataFrame(lr_search.cv_results_)
pivot = res.pivot_table(index='param_clf__C',
                        columns=['param_clf__penalty', 'param_clf__class_weight'],
                        values='mean_test_f1', aggfunc='mean')
pivot.columns = [f'{p}, class_weight={cw}' for p, cw in pivot.columns]

pivot.plot(marker='o', logx=True, figsize=(8, 4))
plt.xlabel('C (log scale)'); plt.ylabel('Mean CV F1')
plt.title('Logistic Regression – effect of C')
plt.tight_layout()
plt.savefig('figures/08_lr_C_tuning.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# **Insight:** The best Logistic Regression uses L2 regularisation with C = 0.5 and `class_weight='balanced'`. Balancing the class weights gives the largest gain in F1, while C has little effect beyond ≈0.1 – only very strong regularisation (C = 0.001) underfits. L2 was preferred over L1, consistent with the correlated numeric features (tenure, TotalCharges, AvgMonthlySpend). CV F1 improved from ≈0.59 (baseline) to ≈0.63.

# %% [markdown]
# ### 4.3 Random Forest
# A Random Forest trains many decision trees on random samples of the data and features, then takes a majority vote. Tuned hyperparameters:
# - `n_estimators`: number of trees (more = more stable, but slower).
# - `max_depth`, `min_samples_split`, `min_samples_leaf`: limit how complex each tree can grow – the main controls against overfitting.
# - `max_features`: how many features each split may consider; fewer = more varied (decorrelated) trees.
# - `class_weight`: handles the class imbalance (`balanced_subsample` re-balances within each tree's bootstrap sample).
# 
# **RandomizedSearchCV** samples 40 random combinations from the ≈4,300 possible ones – far cheaper than a full grid search, and usually finds near-optimal settings.

# %%
rf_pipe = ImbPipeline([
    ('prep', preprocess_tree),          # unscaled preprocessing – trees don't need scaling
    ('clf', RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))
])

rf_dist = {
    'clf__n_estimators': [200, 300, 500],
    'clf__max_depth': [None, 5, 8, 10, 15, 20],
    'clf__min_samples_split': [2, 5, 10, 20],
    'clf__min_samples_leaf': [1, 2, 4, 8, 16],
    'clf__max_features': ['sqrt', 'log2', 0.3, 0.5],
    'clf__class_weight': [None, 'balanced', 'balanced_subsample'],
}

t0 = time.time()
rf_search = RandomizedSearchCV(rf_pipe, rf_dist, n_iter=40, cv=cv, scoring=tune_scoring,
                               refit='f1', n_jobs=-1, random_state=RANDOM_STATE)
rf_search.fit(X_train, y_train)
tuned['Random Forest'] = rf_search

print(f'Done in {time.time() - t0:.1f}s')
print('Best params :', rf_search.best_params_)
print('Best CV F1  :', round(rf_search.best_score_, 4))

# %%
# Best hyperparameters and cross-validation scores for each tuned model
rows = []
for name, s in tuned.items():
    i = s.best_index_
    r = s.cv_results_
    rows.append({
        'Model': name,
        'Best params': {k.replace('clf__', ''): (str(v)[:5] if k == 'smote' else v)
                        for k, v in s.best_params_.items()},
        'CV F1': r['mean_test_f1'][i],
        'CV ROC-AUC': r['mean_test_roc_auc'][i],
        'CV Recall': r['mean_test_recall'][i],
        'CV Precision': r['mean_test_precision'][i],
        'CV Accuracy': r['mean_test_accuracy'][i],
    })
cv_summary = pd.DataFrame(rows).set_index('Model')
pd.set_option('display.max_colwidth', 200)
cv_summary.round(4)

# %% [markdown]
# **Insight:** The best Random Forest uses 300 trees with a shallow maximum depth (8), at least 10 samples to split a node, 30% of features per split, and balanced class weights. Limiting depth stops individual trees from memorising the training data, while using 30% of features per split makes the trees more varied. CV F1 improved from ≈0.55 (baseline) to ≈0.64 – the largest gain of the three models. After tuning, all three models achieve similar cross-validated performance (F1 ≈0.62–0.64, ROC-AUC ≈0.83–0.85), with Random Forest slightly ahead; the final comparison is made on the held-out test set.

# %% [markdown]
# # 5. Evaluation & model comparison on the held-out test set
# Each tuned model (setting B) is evaluated once on the 20% test set it has never seen, and compared with its baseline (setting A).

# %%
# Test-set metrics for each tuned model (best_estimator_ = best settings, refit on full training set)
tuned_test = {name: test_metrics(s.best_estimator_, X_test, y_test) for name, s in tuned.items()}
tuned_test_df = pd.DataFrame(tuned_test).T.round(4)
print('TUNED models – held-out TEST set')
display(tuned_test_df)

# Baseline (A) vs Tuned (B) side by side
comparison = pd.concat({'A: Baseline': baseline_test_df, 'B: Tuned': tuned_test_df}).swaplevel().sort_index()
print('Baseline (A) vs Tuned (B) – TEST set')
comparison

# %%
# Grouped bar chart: baseline vs tuned, one panel per model
plot_df = comparison.reset_index().rename(columns={'level_0': 'Model', 'level_1': 'Setting'})
plot_df = plot_df.melt(id_vars=['Model', 'Setting'], var_name='Metric', value_name='Score')

g = sns.catplot(data=plot_df, x='Metric', y='Score', hue='Setting', col='Model',
                kind='bar', height=4, aspect=1.1, legend_out=False)
sns.move_legend(g, 'upper center', bbox_to_anchor=(0.5, -0.02), ncol=2, title=None)
g.set(ylim=(0, 1))
for ax in g.axes.flat:
    for c in ax.containers:
        ax.bar_label(c, fmt='%.2f', fontsize=7)
g.fig.suptitle('Baseline vs Tuned – test-set metrics', y=1.04)
plt.savefig('figures/09_baseline_vs_tuned.png', bbox_inches='tight')
plt.show()

# Tuned models compared with each other
tuned_test_df.T.plot(kind='bar', figsize=(9, 4))
plt.ylim(0, 1); plt.ylabel('Score'); plt.xticks(rotation=0)
plt.title('Tuned models – test-set comparison')
plt.tight_layout()
plt.savefig('figures/10_tuned_model_comparison.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# **Insight:** Tuning with imbalance handling sharply increased churn **recall** for every model (KNN 0.54→0.83, LR 0.56→0.78, RF 0.51→0.76) and improved F1, while **accuracy and precision decreased**. This is the expected trade-off: the tuned models flag more customers as likely churners, catching far more real churners at the cost of more false alarms. For a retention campaign, missing a churner (lost customer) usually costs more than offering a discount to a loyal customer, so this trade-off is desirable. The **tuned Random Forest** achieves the best F1 (≈0.63) and ROC-AUC (≈0.84) on the test set.

# %% [markdown]
# ### 5.1 Confusion matrices
# Shows exactly how many customers each model classified correctly and incorrectly:
# - **True Negatives** (top-left): loyal customers correctly predicted to stay
# - **False Positives** (top-right): loyal customers wrongly flagged as churners (wasted retention offers)
# - **False Negatives** (bottom-left): churners the model missed (lost customers – the costliest error)
# - **True Positives** (bottom-right): churners correctly caught

# %%
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             PrecisionRecallDisplay, classification_report)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, s) in zip(axes, tuned.items()):
    ConfusionMatrixDisplay.from_estimator(s.best_estimator_, X_test, y_test,
                                          display_labels=['No churn', 'Churn'],
                                          cmap='Blues', ax=ax, colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.savefig('figures/11_confusion_matrices.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# ### 5.2 ROC and Precision-Recall curves
# - **ROC curve:** true positive rate vs false positive rate at every possible threshold. The area under it (AUC) measures how well the model ranks churners above non-churners (0.5 = random guessing).
# - **Precision-Recall curve:** more informative for imbalanced data – shows the trade-off between catching churners (recall) and being right when flagging them (precision). The dashed "no-skill" line is the churn rate (≈0.27).

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for name, s in tuned.items():
    RocCurveDisplay.from_estimator(s.best_estimator_, X_test, y_test, ax=ax[0], name=name)
    PrecisionRecallDisplay.from_estimator(s.best_estimator_, X_test, y_test, ax=ax[1], name=name)

ax[0].plot([0, 1], [0, 1], 'k--', lw=1, label='Random (AUC = 0.5)')
ax[0].set_title('ROC curves (test set)'); ax[0].legend()
ax[1].axhline(y_test.mean(), ls='--', c='k', lw=1, label=f'No-skill ({y_test.mean():.2f})')
ax[1].set_title('Precision-Recall curves (test set)'); ax[1].legend()

plt.tight_layout()
plt.savefig('figures/12_roc_pr_curves.png', bbox_inches='tight')
plt.show()

# %%
for name, s in tuned.items():
    print('=' * 60, '\n', name)
    print(classification_report(y_test, s.best_estimator_.predict(X_test),
                                target_names=['No churn', 'Churn'], digits=3))

# %% [markdown]
# ### 5.3 Overfitting check
# A large gap between training and test scores means the model memorised the training data instead of learning general patterns.

# %%
rows = []
for name, s in tuned.items():
    m = s.best_estimator_
    rows.append({'Model': name,
                 'Train F1':      f1_score(y_train, m.predict(X_train)),
                 'Test F1':       f1_score(y_test,  m.predict(X_test)),
                 'Train ROC-AUC': roc_auc_score(y_train, m.predict_proba(X_train)[:, 1]),
                 'Test ROC-AUC':  roc_auc_score(y_test,  m.predict_proba(X_test)[:, 1])})
overfit_df = pd.DataFrame(rows).set_index('Model').round(4)
overfit_df

# %% [markdown]
# **Insights:**
# - All three models catch most churners (recall 0.76–0.83), with KNN missing the fewest but raising the most false alarms.
# - ROC curves of Random Forest and Logistic Regression almost overlap (AUC ≈0.84–0.85); KNN is slightly lower.
# - Overfitting check: Logistic Regression shows the smallest train–test gap (most stable), Random Forest a moderate gap kept under control by limiting tree depth to 8.

# %% [markdown]
# ### 5.4 Model interpretation – which features drive churn?
# - **Random Forest feature importance:** how much each feature reduces impurity across all trees (higher = more useful for splitting).
# - **Logistic Regression coefficients:** on standardised features, so they are directly comparable. Positive = increases the odds of churn; negative = decreases them. `exp(coef)` gives the **odds ratio**.

# %%
rf_best = tuned['Random Forest'].best_estimator_
names = rf_best.named_steps['prep'].get_feature_names_out()
imp = pd.Series(rf_best.named_steps['clf'].feature_importances_, index=names).sort_values()

plt.figure(figsize=(8, 9))
imp.tail(20).plot(kind='barh', color='#66c2a5')
plt.title('Random Forest – top 20 feature importances')
plt.tight_layout()
plt.savefig('figures/13_rf_feature_importance.png', bbox_inches='tight')
plt.show()

print('Top 10 features:')
print(imp.sort_values(ascending=False).head(10).round(4))

# %%
lr_best = tuned['Logistic Regression'].best_estimator_
names = lr_best.named_steps['prep'].get_feature_names_out()
coef = pd.Series(lr_best.named_steps['clf'].coef_[0], index=names).sort_values()

plt.figure(figsize=(8, 10))
plt.barh(coef.index, coef.values, color=['#d73027' if v > 0 else '#4575b4' for v in coef.values])
plt.axvline(0, c='k', lw=0.8)
plt.title('Logistic Regression coefficients (red = increases churn odds)')
plt.tight_layout()
plt.savefig('figures/14_lr_coefficients.png', bbox_inches='tight')
plt.show()

print('Top 5 churn-increasing features (odds ratios):')
print(np.exp(coef.sort_values(ascending=False).head(5)).round(2))
print('\nTop 5 churn-reducing features (odds ratios):')
print(np.exp(coef.sort_values().head(5)).round(2))

# %% [markdown]
# ### 5.5 Choosing the best model
# Models are compared on **F1** and **ROC-AUC** (the most suitable metrics for this imbalanced problem), with **Recall** as a tie-breaker because missing a churner is the costliest error.

# %%
best_name = tuned_test_df['F1'].idxmax()
print('Best model by test F1:', best_name)
print(tuned_test_df.loc[best_name])

# %% [markdown]
# **Insights:**
# - Both models agree on the main churn drivers: **contract type, tenure, fibre-optic internet and charges** – matching the EDA findings. Month-to-month customers have ≈1.85× higher churn odds, fibre-optic users ≈1.9×; long tenure and two-year contracts strongly reduce churn.
# - Gender has negligible importance/coefficient, supporting the EDA finding that it does not drive churn.
# 
# **Best model:** The **tuned Random Forest** achieved the highest test F1 (0.629) and ROC-AUC (0.845), with recall of 0.762. However, **Logistic Regression** is very close (F1 0.612, AUC 0.842), shows almost no overfitting (train/test AUC gap 0.007 vs 0.063 for RF), and is far easier to explain through odds ratios. If interpretability is required by the business (e.g. explaining to customers or regulators why they were flagged), Logistic Regression is a strong alternative with only a small loss in performance. Of the engineered features, `AvgMonthlySpend` ranks 7th in Random Forest importance, while `NumServices` does not appear in the top 10 – so only one engineered feature contributed noticeably.

# %% [markdown]
# # 6. Task 3 – Fairness check
# To support the AI-ethics discussion, the best model's performance is compared across **gender** and **senior-citizen** groups. Large gaps in recall (how many real churners are caught) or in predicted churn rate between groups would indicate potential bias. Gender was kept as a feature so it could be audited; EDA showed it has no real effect on churn, so we also test whether removing it changes performance.

# %%
best_model = tuned[best_name].best_estimator_
pred_test = best_model.predict(X_test)

def group_metrics(attr):
    """Compare actual vs predicted churn and model performance for each group of an attribute."""
    rows = []
    for g in X_test[attr].unique():
        mask = (X_test[attr] == g).values
        rows.append({attr: g,
                     'n': mask.sum(),
                     'Actual churn rate':    y_test[mask].mean(),
                     'Predicted churn rate': pred_test[mask].mean(),
                     'Recall (TPR)': recall_score(y_test[mask], pred_test[mask]),
                     'Precision':    precision_score(y_test[mask], pred_test[mask]),
                     'F1':           f1_score(y_test[mask], pred_test[mask])})
    return pd.DataFrame(rows).set_index(attr).round(3)

for attr in ['gender', 'SeniorCitizen']:
    print(f'--- {best_name}: performance by {attr} ---')
    display(group_metrics(attr))

# %%
from sklearn.base import clone

# Same best model, retrained WITHOUT the gender column
X_tr_ng = X_train.drop(columns=['gender'])
X_te_ng = X_test.drop(columns=['gender'])
cat_ng = [c for c in categorical_features if c != 'gender']

prep_ng = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'), numeric_features),     # RF: no scaling needed
    ('cat', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False), cat_ng)
])

model_ng = clone(best_model)          # copy of the best model's settings (untrained)
model_ng.set_params(prep=prep_ng)     # swap in preprocessing without gender
model_ng.fit(X_tr_ng, y_train)

print(pd.DataFrame({'With gender':    test_metrics(best_model, X_test, y_test),
                    'Without gender': test_metrics(model_ng, X_te_ng, y_test)}).round(4))

# %% [markdown]
# **Insights (fairness):**
# - **Gender:** the model performs almost equally for male and female customers (similar F1), and removing gender slightly improves F1 (0.629 → 0.634). Gender can therefore be excluded from a deployed model ("fairness through unawareness") at no cost.
# - **Senior citizens:** the model predicts churn far more often for seniors (≈0.6 vs ≈0.3). This partly reflects a real difference in churn rates, but the over-prediction means seniors would receive more retention contacts. If retention offers are beneficial this is harmless; if the model were used for negative actions (e.g. stricter credit terms), it would be discriminatory and age should be reviewed.
# - Removing a sensitive attribute does not guarantee fairness: other features (e.g. payment method, dependents) can act as **proxies**. Group-level performance should therefore be **monitored after deployment**.

# %% [markdown]
# # 7. Save results for the report

# %%
os.makedirs('results', exist_ok=True)
comparison.to_csv('results/baseline_vs_tuned_test_metrics.csv')
cv_summary.to_csv('results/tuned_cv_summary.csv')
overfit_df.to_csv('results/overfitting_check.csv')
print('Saved results:', sorted(os.listdir('results')))
print('Saved figures:', sorted(os.listdir('figures')))

# %% [markdown]
# # 8. Conclusion
# - **EDA:** churn (26.5%) is driven mainly by month-to-month contracts, short tenure, fibre-optic internet, electronic-check payment and lack of security/support services; gender has no effect.
# - **Preprocessing:** fixed 11 hidden missing values, merged redundant categories, engineered `NumServices` and `AvgMonthlySpend`, and used leakage-free pipelines with scaling for KNN/LR only.
# - **Results:** tuning with imbalance handling raised recall from ≈0.51–0.56 to ≈0.76–0.83 for all models. The **tuned Random Forest** performed best (test F1 0.629, ROC-AUC 0.845), with Logistic Regression a close, more interpretable alternative (F1 0.612, AUC 0.842).
# - **Ethics:** performance is similar across genders and removing gender does not hurt performance; senior citizens receive more churn predictions, which should be monitored after deployment.


