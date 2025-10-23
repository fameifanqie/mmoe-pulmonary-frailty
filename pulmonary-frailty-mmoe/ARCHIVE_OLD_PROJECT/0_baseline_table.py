#!/usr/bin/env python
# 0_baseline_table.py
# Generate baseline characteristics table from ../final_filtered_data新1.csv
# Outputs: ../results/tables/baseline_table.csv/.xlsx and a codebook csv
# Extended: feature screening reports (VIF, correlation heatmap, variance/correlation selection)

from __future__ import annotations
import mpl_nogui  # noqa: F401
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from typing import List

# Optional sklearn imports for LASSO selection
try:
    from sklearn.preprocessing import StandardScaler  # type: ignore
    from sklearn.linear_model import LogisticRegressionCV  # type: ignore
    _HAS_SK = True
except Exception:
    _HAS_SK = False

# Human-readable label maps (tentative, please verify with CHARLS codebook).
# If an observed code is not in the map, we keep the original value.
LABEL_MAPS = {
    'gender': {1: 'male', 2: 'female', 0: 'unknown'},
    'marry': {1:'married', 2:'partnered', 3:'divorced', 4:'widowed', 5:'never', 0:'unknown'},
    'hear': {1:'excellent', 2:'very good', 3:'good', 4:'fair', 5:'poor'},
    'eyesight_distance': {1:'excellent', 2:'very good', 3:'good', 4:'fair', 5:'poor'},
    'srh': {1:'excellent', 2:'very good', 3:'good', 4:'fair', 5:'poor'},
    'water': {1:'tap', 2:'well', 3:'spring', 4:'river/lake', 5:'bottled', 6:'other'},
    'drinkl': {1:'never', 2:'rarely', 3:'sometimes', 4:'often'},
}
# Canonical display orders for selected columns (by label).
ORDERS = {
    'gender': ['male','female','unknown'],
    'marry': ['married','partnered','divorced','widowed','never','unknown'],
    'hear': ['excellent','very good','good','fair','poor'],
    'eyesight_distance': ['excellent','very good','good','fair','poor'],
    'srh': ['excellent','very good','good','fair','poor'],
    'water': ['tap','well','spring','river/lake','bottled','other'],
    'drinkl': ['never','rarely','sometimes','often'],
}

# Optional: load variable/value label dictionary from labels.xlsx
# Expected flexible schema across any sheet:
# - columns like: variable | code/value/level | label/label_en/meaning/英文
# - optional variable display name: display_name/variable_label/英文变量名

def _lower(s):
    return str(s).strip().lower().replace(' ', '_')

def try_load_labels_xlsx(path: Path):
    import pandas as pd
    if not path.exists():
        return None, None
    try:
        xls = pd.read_excel(path, sheet_name=None)
    except Exception:
        return None, None
    label_maps = {}
    var_pretty = {}
    for sheet, df in xls.items():
        cols = {_lower(c): c for c in df.columns}
        candidates_var = [c for k,c in cols.items() if 'variable' in k or '字段' in k or '变量' in k]
        candidates_code = [c for k,c in cols.items() if any(key in k for key in ['code','value','level','取值','编码','类别'])]
        candidates_label = [c for k,c in cols.items() if any(key in k for key in ['label','meaning','desc','name','英文','含义'])]
        candidates_vname = [c for k,c in cols.items() if any(key in k for key in ['display_name','variable_label','英文变量','变量名'])]
        if not candidates_var:
            continue
        vcol = candidates_var[0]
        if candidates_vname:
            # build pretty name map (last wins)
            for _, row in df[[vcol, candidates_vname[0]]].dropna().iterrows():
                var_pretty[str(row[vcol])] = str(row[candidates_vname[0]])
        if candidates_code and candidates_label:
            v = df[[vcol, candidates_code[0], candidates_label[0]]].dropna()
            for _, row in v.iterrows():
                var = str(row[vcol])
                code = row[candidates_code[0]]
                lab = str(row[candidates_label[0]])
                label_maps.setdefault(var, {})
                label_maps[var][code] = lab
    return label_maps, var_pretty

DATA = Path('..') / 'final_filtered_data新1.csv'
OUT_DIR = Path('..') / 'results' / 'tables'
OUT_DIR.mkdir(parents=True, exist_ok=True)
LABELS_XLSX = Path('..') / 'labels.xlsx'

# Columns expected from CHARLS (provided by user)
COLS = [
    'ID','hibpe','hearte','gender','marry','diabe','stroke','psyche','arthre','kidneye','digeste','memrye','drinkl','retire','act_4','ea001s1','ea001s3','disability','water','hibpe_1','iadl','age','hear','eyesight_distance','cesd10','adlab_c','srh','2011-frailty_index','2013-frailty','2015-frailty','2018-frailty'
]

# Minimal label map (kept generic, do not assume specific encodings)
BINARY_LIKE = ['hibpe','hearte','diabe','stroke','psyche','arthre','kidneye','digeste','memrye','drinkl','retire','disability','hibpe_1']
CATEGORICAL = ['gender','marry','water','hear','eyesight_distance','srh']
CONTINUOUS  = ['age','cesd10','adlab_c','2011-frailty-index']
TARGETS = ['2013-frailty','2015-frailty','2018-frailty']

# Handle the minus/underscore variation in column name safely
FI2011_CANDIDATES = ['2011-frailty_index', '2011-frailty-index']

def find_fi2011_col(df: pd.DataFrame) -> str|None:
    for c in FI2011_CANDIDATES:
        if c in df.columns:
            return c
    return None


def summarize_counts(df: pd.DataFrame, cols):
    rows = []
    for c in cols:
        if c in df.columns:
            series = df[c]
            # derive label if mapping exists
            mapper = LABEL_MAPS.get(c)
            if mapper is not None:
                labels = series.map(lambda x: mapper.get(x, mapper.get(int(x), str(x))) if pd.notna(x) else x)
            else:
                labels = series
            # define order if provided
            order = ORDERS.get(c)
            if order is not None:
                labels = pd.Categorical(labels, categories=order, ordered=True)
            tmp = pd.DataFrame({'code': series, 'label': labels})
            vc = tmp.value_counts(dropna=False).reset_index(name='n')
            total = len(df)
            for _, row in vc.iterrows():
                rows.append({'variable': c, 'level_code': row['code'], 'level_label': row['label'], 'n': int(row['n']), 'pct': float(row['n']/total)})
    return pd.DataFrame(rows)


def summarize_continuous(df: pd.DataFrame, cols):
    rows = []
    for c in cols:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors='coerce')
            rows.append({
                'variable': c,
                'n': int(s.notna().sum()),
                'mean': float(s.mean()),
                'sd': float(s.std()),
                'median': float(s.median()),
                'p25': float(s.quantile(0.25)),
                'p75': float(s.quantile(0.75)),
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description='Baseline tables and feature screening')
    ap.add_argument('--var-threshold', type=float, default=1e-6, help='variance threshold for near-constant feature drop (report only)')
    ap.add_argument('--corr-threshold', type=float, default=0.90, help='absolute correlation threshold to flag/drop one of a highly correlated pair (report only)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--spearman-mode', choices=['continuous','continuous+ordinal','all-numeric','all'], default='all', help='which columns to include in Spearman/VIF screening')
    ap.add_argument('--min-unique', type=int, default=6, help='min unique values to treat numeric column as continuous when --spearman-mode=all-numeric')
    ap.add_argument('--vif-threshold', type=float, default=10.0, help='VIF threshold; when abs(Spearman)>=corr-threshold, drop the one with higher VIF if its VIF>threshold (tie -> lower variance)')
    ap.add_argument('--lasso-select', action='store_true', help='run LASSO (multinomial logistic with L1) after Spearman+VIF to further screen features (report only)')
    ap.add_argument('--lasso-merge', choices=['union','intersection'], default='union', help='merge rule across tasks for LASSO-selected features')
    ap.add_argument('--lasso-cs', default='0.01,0.1,1,10', help='comma-separated C grid for LogisticRegressionCV when --lasso-select is on')
    args = ap.parse_args()

    df = pd.read_csv(DATA)
    # Override label maps/order by labels.xlsx if available
    try:
        label_maps_new, var_pretty = try_load_labels_xlsx(LABELS_XLSX)
        if label_maps_new:
            for k, mp in label_maps_new.items():
                if k in df.columns:
                    LABEL_MAPS[k] = mp
        # optional pretty names stored for later merge into outputs if needed
    except Exception as e:
        print('labels.xlsx load failed:', e)
    # Keep only provided columns if present
    keep = [c for c in COLS if c in df.columns]
    df = df[keep]

    # Targets distribution (per-task 3-class)
    targ = [c for c in TARGETS if c in df.columns]
    target_dist = summarize_counts(df, targ)
    target_dist.to_csv(OUT_DIR / 'targets_distribution.csv', index=False)

    # Binary-like comorbidities and categorical summaries
    bin_df = summarize_counts(df, [c for c in BINARY_LIKE if c in df.columns])
    cat_df = summarize_counts(df, [c for c in CATEGORICAL if c in df.columns])

    # Continuous summaries (age, cesd10, adlab_c, FI2011 if available)
    cont_cols = [c for c in ['age','cesd10','adlab_c'] if c in df.columns]
    fi_col = find_fi2011_col(df)
    if fi_col:
        cont_cols.append(fi_col)
    cont_df = summarize_continuous(df, cont_cols)

    # Merge to one Excel with sheets
    with pd.ExcelWriter(OUT_DIR / 'baseline_table.xlsx') as writer:
        bin_df.to_excel(writer, sheet_name='binary_like', index=False)
        cat_df.to_excel(writer, sheet_name='categorical_labeled', index=False)
        cont_df.to_excel(writer, sheet_name='continuous', index=False)
        target_dist.to_excel(writer, sheet_name='targets', index=False)

    # Also provide a compact CSV (one sheet per file)
    bin_df.to_csv(OUT_DIR / 'baseline_binary_like.csv', index=False)
    cat_df.to_csv(OUT_DIR / 'baseline_categorical_labeled.csv', index=False)
    cont_df.to_csv(OUT_DIR / 'baseline_continuous.csv', index=False)

    # Minimal codebook (variable -> tentative meaning)
    codebook = [
        ('hibpe','hypertension (history/diagnosis)'),
        ('hearte','heart disease'),
        ('gender','sex'),
        ('marry','marital status'),
        ('diabe','diabetes'),
        ('stroke','stroke'),
        ('psyche','mental/psychological condition'),
        ('arthre','arthritis'),
        ('kidneye','kidney disease'),
        ('digeste','digestive disease'),
        ('memrye','memory related condition'),
        ('drinkl','drinking status'),
        ('retire','retirement status'),
        ('act_4','physical activity indicator'),
        ('ea001s1','region/education (CHARLS var, confirm)'),
        ('ea001s3','region/education (CHARLS var, confirm)'),
        ('disability','disability indicator'),
        ('water','drinking/tap water type'),
        ('hibpe_1','hypertension (alt encoding)'),
        ('iadl','instrumental ADL score/indicator'),
        ('age','age (years)'),
        ('hear','hearing status'),
        ('eyesight_distance','distance eyesight'),
        ('cesd10','CESD-10 depression score'),
        ('adlab_c','ADL score (composite)'),
        ('srh','self-rated health'),
        ('2011-frailty_index','baseline frailty index 2011'),
        ('2013-frailty','frailty label 2013 (3-class)'),
        ('2015-frailty','frailty label 2015 (3-class)'),
        ('2018-frailty','frailty label 2018 (3-class)'),
    ]
    codebook_df = pd.DataFrame(codebook, columns=['variable','tentative_meaning'])
    try:
        _, var_pretty = try_load_labels_xlsx(LABELS_XLSX)
        if var_pretty:
            codebook_df['display_name'] = codebook_df['variable'].map(lambda x: var_pretty.get(x, ''))
    except Exception:
        pass
    codebook_df.to_csv(OUT_DIR / 'baseline_codebook.csv', index=False)

    # --- Feature screening reports (continuous features only) ---
    FS_DIR = OUT_DIR / 'feature_screening'
    FS_DIR.mkdir(parents=True, exist_ok=True)

    def _feature_screen_reports(df: pd.DataFrame, cont_cols: list[str]):
        # Keep only numeric continuous columns; coerce to numeric
        X = df[cont_cols].apply(pd.to_numeric, errors='coerce')
        X = X.dropna(axis=0, how='any')
        if X.empty or X.shape[1] < 1:
            print('feature screening skipped: no continuous columns or data')
            return

        # Variance per feature
        variances = X.var(axis=0).rename('variance')
        variances.to_csv(FS_DIR / 'variance.csv', header=True)

        # 1) Spearman correlation matrix for redundancy detection
        corr_s = X.corr(method='spearman')
        corr_s.to_csv(FS_DIR / 'corr_matrix_spearman.csv')

        # Advanced heatmaps: clustered heatmap + triangular heatmap (if seaborn available)
        try:
            import seaborn as sns  # type: ignore
            # Sizing & typography tuned by matrix size
            n = len(corr_s.columns)
            figsz = min(max(9, 0.32 * n), 28)
            ticksize = 9 if n <= 25 else (7 if n <= 50 else 6 if n <= 80 else 5)
            step = 1 if n <= 40 else int(np.ceil(n / 40))  # keep ~40 labels at most

            # Pretty/short labels; x 轴不换行、y 轴必要时换行
            import re, textwrap
            pretty_map = locals().get('var_pretty', {}) or {}
            def _nice_nowrap(s: str) -> str:
                s = pretty_map.get(s, s)
                return re.sub(r'[\-_]+', ' ', str(s))
            def _nice_wrap(s: str) -> str:
                base = _nice_nowrap(s)
                width = 12 if n <= 40 else (10 if n <= 70 else 8)
                return '\n'.join(textwrap.wrap(base, width=width, break_long_words=False, break_on_hyphens=True)) or base

            # Clustered heatmap with dendrograms
            cg = sns.clustermap(
                corr_s,
                cmap='coolwarm', center=0, vmin=-1, vmax=1,
                linewidths=0.2, figsize=(figsz, figsz),
                xticklabels=True, yticklabels=True,
                dendrogram_ratio=(.08, .08), cbar_pos=(.02, .82, .03, .12),
                cbar_kws={'label': 'Spearman ρ'}
            )
            # Format tick labels: rotate, set size, and thin density
            axh = cg.ax_heatmap
            # Reorder indices for labels
            col_order = cg.dendrogram_col.reordered_ind if hasattr(cg, 'dendrogram_col') else list(range(n))
            row_order = cg.dendrogram_row.reordered_ind if hasattr(cg, 'dendrogram_row') else list(range(n))
            col_labels = [_nice_nowrap(corr_s.columns[i]) for i in col_order]
            row_labels = [_nice_wrap(corr_s.columns[i]) for i in row_order]
            axh.set_xticklabels(col_labels)
            axh.set_yticklabels(row_labels)
            for lbl in axh.get_xticklabels():
                lbl.set_rotation(90)
                lbl.set_ha('center')
                lbl.set_fontsize(ticksize)
            for lbl in axh.get_yticklabels():
                lbl.set_fontsize(ticksize)
            if step > 1:
                for i, lbl in enumerate(axh.get_yticklabels()):
                    if i % step != 0:
                        lbl.set_visible(False)
            axh.set_title('Spearman Correlation (Clustered)', pad=12)
            cg.savefig(FS_DIR / 'corr_clustermap_spearman.svg', bbox_inches='tight', pad_inches=0.25)
            cg.savefig(FS_DIR / 'corr_clustermap_spearman.pdf', bbox_inches='tight', pad_inches=0.25)
            # Reorder matrix by clustering for cleaner triangle plot
            order = cg.dendrogram_row.reordered_ind if hasattr(cg, 'dendrogram_row') else list(range(n))
            corr_ord = corr_s.iloc[order, :].iloc[:, order]
            plt.close(cg.fig)

            # Triangular (lower) heatmap in clustered order
            mask = np.triu(np.ones_like(corr_ord, dtype=bool), k=1)
            fig, ax = plt.subplots(figsize=(figsz, figsz))
            sns.heatmap(
                corr_ord, mask=mask, cmap='coolwarm', center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.4, linecolor='white',
                cbar_kws={'shrink': 0.85, 'label': 'Spearman ρ'},
                xticklabels=True, yticklabels=True
            )
            ax.set_title('Spearman Correlation (Lower Triangle, Clustered)', pad=12)
            # Apply pretty labels: x 轴不换行竖排，y 轴可换行
            ord_labels_x = [_nice_nowrap(corr_s.columns[i]) for i in order]
            ord_labels_y = [_nice_wrap(corr_s.columns[i]) for i in order]
            ax.set_xticklabels(ord_labels_x)
            ax.set_yticklabels(ord_labels_y)
            ax.tick_params(axis='x', labelrotation=90, labelsize=ticksize)
            ax.tick_params(axis='y', labelsize=ticksize)
            if step > 1:
                for i, lbl in enumerate(ax.get_yticklabels()):
                    if i % step != 0:
                        lbl.set_visible(False)
            # Extra margins to avoid overlap
            fig.subplots_adjust(left=0.18 if n > 40 else 0.14, bottom=0.40 if n > 40 else 0.28, right=0.98, top=0.92)
            fig.savefig(FS_DIR / 'corr_heatmap_spearman.svg', bbox_inches='tight', pad_inches=0.2)
            fig.savefig(FS_DIR / 'corr_heatmap_spearman.pdf', bbox_inches='tight', pad_inches=0.2)
            plt.close(fig)
        except Exception:
            # Fallback: basic matplotlib heatmap (no clustering)
            n = len(corr_s.columns)
            fig, ax = plt.subplots(figsize=(max(8, 0.4*n), max(6, 0.35*n)))
            cax = ax.imshow(corr_s.values, vmin=-1, vmax=1, cmap='coolwarm', origin='lower')
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ticksize = 9 if n <= 25 else (7 if n <= 50 else 6 if n <= 80 else 5)
            step = 1 if n <= 40 else int(np.ceil(n / 40))
            import re
            pretty_map = locals().get('var_pretty', {}) or {}
            def _clean(s):
                return re.sub(r'[\-_]+', ' ', str(pretty_map.get(s, s)))
            labels = [_clean(c) for c in corr_s.columns]
            ax.set_xticklabels(labels, rotation=90, ha='center', fontsize=ticksize)
            ax.set_yticklabels(labels, fontsize=ticksize)
            if step > 1:
                for i, lbl in enumerate(ax.get_yticklabels()):
                    if i % step != 0:
                        lbl.set_visible(False)
            ax.set_title('Spearman Correlation Heatmap')
            fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04, label='Spearman ρ')
            fig.subplots_adjust(left=0.16 if n > 40 else 0.12, bottom=0.26 if n > 40 else 0.16, right=0.98, top=0.92)
            fig.savefig(FS_DIR / 'corr_heatmap_spearman.svg', bbox_inches='tight', pad_inches=0.2)
            fig.savefig(FS_DIR / 'corr_heatmap_spearman.pdf', bbox_inches='tight', pad_inches=0.2)
            plt.close(fig)

        # 2) VIF via inverse Pearson correlation matrix (standardized variables)
        corr_p = X.corr(method='pearson')
        corr_p.to_csv(FS_DIR / 'corr_matrix_pearson.csv')
        try:
            R = corr_p.values
            eps = 1e-8
            R = R + eps * np.eye(R.shape[0])
            Rinv = np.linalg.inv(R)
            vif_vals = np.diag(Rinv)
            vif_df = pd.DataFrame({'variable': cont_cols, 'vif': vif_vals})
        except Exception as e:
            print('VIF computation failed, writing NaNs:', e)
            vif_df = pd.DataFrame({'variable': cont_cols, 'vif': [np.nan]*len(cont_cols)})
        try:
            vif_df.to_csv(FS_DIR / 'vif.csv', index=False)
        except PermissionError:
            alt = FS_DIR / 'vif.formatted.csv'
            vif_df.to_csv(alt, index=False)
            print(f'[warn] vif.csv is locked; wrote to {alt.name} instead')

        # 3) Selection rule (report-only):
        #    - Low variance: drop
        #    - High Spearman correlation (|ρ| >= threshold):
        #         if max(VIFi,VIFj) > vif-threshold, drop the one with higher VIF; else keep both (since multicollinearity risk is small)
        #         tie/NaN -> fallback by variance（drop lower variance）
        low_var = set(variances[variances <= args.var_threshold].index.tolist())
        high_corr_pairs = []
        drops_corr = set()
        cols = list(corr_s.columns)
        vif_map = dict(zip(vif_df['variable'], vif_df['vif']))
        for i in range(len(cols)):
            for j in range(i+1, len(cols)):
                rho = corr_s.iloc[i, j]
                if np.isnan(rho):
                    continue
                if abs(rho) >= args.corr_threshold:
                    ci, cj = cols[i], cols[j]
                    vi, vj = variances.get(ci, np.nan), variances.get(cj, np.nan)
                    vifi, vifj = vif_map.get(ci, np.nan), vif_map.get(cj, np.nan)
                    # Only drop when the higher VIF exceeds threshold; otherwise keep both
                    decision = 'kept_both'
                    drop = None
                    keep = None
                    if np.isfinite(vifi) and np.isfinite(vifj) and max(vifi, vifj) > args.vif_threshold:
                        # drop higher VIF; tie -> drop lower variance
                        if vifi > vifj:
                            drop, keep = ci, cj
                            decision = 'drop_higher_VIF'
                        elif vifj > vifi:
                            drop, keep = cj, ci
                            decision = 'drop_higher_VIF'
                        else:
                            # tie by VIF -> fallback by variance
                            drop = ci if vi <= vj else cj
                            keep = cj if vi <= vj else ci
                            decision = 'tie_VIF_drop_lower_variance'
                    elif not (np.isfinite(vifi) and np.isfinite(vifj)):
                        # Missing VIF -> fallback by variance
                        drop = ci if vi <= vj else cj
                        keep = cj if vi <= vj else ci
                        decision = 'nan_VIF_drop_lower_variance'

                    if drop is not None:
                        drops_corr.add(drop)
                    high_corr_pairs.append({
                        'pair': f'{ci}~{cj}',
                        'abs_spearman': float(abs(rho)),
                        'vif_ci': float(vifi) if np.isfinite(vifi) else np.nan,
                        'vif_cj': float(vifj) if np.isfinite(vifj) else np.nan,
                        'dropped': drop if drop is not None else '',
                        'kept': keep if keep is not None else '',
                        'decision': decision
                    })
        pd.DataFrame(high_corr_pairs).to_csv(FS_DIR / 'high_corr_pairs.csv', index=False)

        dropped = set(low_var) | drops_corr
        kept = [c for c in cont_cols if c not in dropped]
        rep_rows = []
        vif_idx = vif_df.set_index('variable') if not vif_df.empty else None
        for c in cont_cols:
            rep_rows.append({
                'variable': c,
                'keep': c in kept,
                'reason': ('low_variance' if c in low_var else ('high_correlation' if c in drops_corr else 'ok')),
                'variance': float(variances.get(c, np.nan)),
                'vif': float(vif_idx.loc[c, 'vif']) if (vif_idx is not None and c in vif_idx.index) else np.nan,
            })
        rep = pd.DataFrame(rep_rows)
        rep.to_csv(FS_DIR / 'feature_screening_report.csv', index=False)
        # Also emit final kept list
        pd.Series(kept, name='kept_continuous_features').to_csv(FS_DIR / 'kept_continuous_features.csv', index=False)

    # Decide which columns go into Spearman/VIF screening
    spearman_cols = list(cont_cols)
    if args.spearman_mode == 'continuous+ordinal':
        ordinal_candidates = [c for c in ['iadl','srh','hear','eyesight_distance'] if c in df.columns]
        # avoid duplicates
        spearman_cols = list(dict.fromkeys(spearman_cols + ordinal_candidates))
    elif args.spearman_mode == 'all-numeric':
        import numpy as _np
        num_cols = df.select_dtypes(include=[_np.number]).columns.tolist()
        # exclude ID and targets
        excl = set(['ID'] + [c for c in TARGETS if c in df.columns])
        # treat low-cardinality numeric as categorical and drop them
        auto = []
        for c in num_cols:
            if c in excl:
                continue
            if df[c].nunique(dropna=True) >= args.min_unique:
                auto.append(c)
        spearman_cols = auto
    elif args.spearman_mode == 'all':
        import numpy as _np
        num_cols = df.select_dtypes(include=[_np.number]).columns.tolist()
        excl = set(['ID'] + [c for c in TARGETS if c in df.columns])
        spearman_cols = [c for c in num_cols if c not in excl]
    # Run screening on chosen columns
    kept_stepA_path = FS_DIR / 'kept_continuous_features.csv'
    _feature_screen_reports(df, spearman_cols)

    # --- Optional LASSO selection (after Spearman+VIF) ---
    if args.lasso_select:
        if not _HAS_SK:
            print('sklearn not available: skip LASSO selection')
        else:
            LASSO_DIR = FS_DIR / 'lasso'
            LASSO_DIR.mkdir(parents=True, exist_ok=True)
            # Feature candidates: numeric columns except ID and targets
            num_cols_all = df.select_dtypes(include=[np.number]).columns.tolist()
            exclude = set(['ID'] + [c for c in TARGETS if c in df.columns])
            feat_all = [c for c in num_cols_all if c not in exclude]
            # If kept list exists, restrict to it for columns that were screened
            try:
                keptA = pd.read_csv(kept_stepA_path)['kept_continuous_features'].astype(str).tolist()
            except Exception:
                keptA = []
            # Simple rule: among spearman_cols, keep only those in keptA; others (not in spearman screening) are retained
            feat_candidates = []
            for c in feat_all:
                if c in spearman_cols:
                    if c in keptA:
                        feat_candidates.append(c)
                else:
                    feat_candidates.append(c)

            # Prepare C grid
            try:
                Cs = [float(x) for x in args.lasso_cs.split(',') if x.strip()]
            except Exception:
                Cs = [0.01, 0.1, 1.0, 10.0]

            def run_lasso_for_task(task_col: str):
                X = df[feat_candidates].apply(pd.to_numeric, errors='coerce')
                y = pd.to_numeric(df[task_col], errors='coerce').astype('Int64')
                mask = X.notna().all(axis=1) & y.notna()
                X = X[mask]
                y = y[mask].astype(int)
                if X.shape[0] < 10 or X.shape[1] < 1:
                    return [], pd.DataFrame()
                scaler = StandardScaler()
                Xs = scaler.fit_transform(X.values)
                # Multinomial logistic regression with L1
                clf = LogisticRegressionCV(Cs=Cs, penalty='l1', solver='saga', multi_class='multinomial', cv=5, n_jobs=-1, max_iter=2000, refit=True)
                clf.fit(Xs, y)
                coefs = clf.coef_  # (n_classes, n_features)
                sel_mask = (np.abs(coefs).sum(axis=0) > 1e-8)
                selected = [feat_candidates[i] for i, s in enumerate(sel_mask) if s]
                # export coefficients per feature
                coef_df = pd.DataFrame(coefs.T, index=feat_candidates)
                coef_df.columns = [f'class_{i}' for i in range(coef_df.shape[1])]
                return selected, coef_df

            selected_per_task = {}
            coef_tables = {}
            for tgt in [c for c in TARGETS if c in df.columns]:
                sel, coef_df = run_lasso_for_task(tgt)
                selected_per_task[tgt] = sel
                coef_tables[tgt] = coef_df
                # write per-task files
                pd.Series(sel, name='selected_features').to_csv(LASSO_DIR / f'lasso_selected_{tgt}.csv', index=False)
                if not coef_df.empty:
                    coef_df.to_csv(LASSO_DIR / f'lasso_coef_{tgt}.csv')

            # merge across tasks
            sets = [set(v) for v in selected_per_task.values()]
            merged = set()
            if sets:
                if args.lasso_merge == 'union':
                    merged = set.union(*sets)
                else:
                    merged = set.intersection(*sets) if len(sets) > 1 else sets[0]
            pd.Series(sorted(merged), name='lasso_selected_merged').to_csv(LASSO_DIR / 'lasso_selected_merged.csv', index=False)

            # Final list after both steps: only those in merged AND (not screened) OR (kept by stepA if screened)
            spearman_set = set(spearman_cols)
            keptA_set = set(keptA)
            final = []
            for f in sorted(merged):
                if f in spearman_set:
                    if f in keptA_set:
                        final.append(f)
                else:
                    final.append(f)
            pd.Series(final, name='final_selected_features').to_csv(LASSO_DIR / 'final_selected_features.csv', index=False)

    # --- Baseline statistical analysis (group-wise tests vs targets) ---
    STATS_DIR = OUT_DIR / 'baseline_stats'
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import scipy.stats as stats  # type: ignore
    except Exception:
        stats = None
        print('scipy not available: baseline statistical tests will have NaN p-values')

    def _cramers_v(table: np.ndarray) -> float:
        # Cramer's V effect size for chi-square
        chi2 = ((table - (table.sum(0, keepdims=True) * table.sum(1, keepdims=True) / table.sum())) ** 2 / (table.sum(0, keepdims=True) * table.sum(1, keepdims=True) / table.sum())).sum()
        n = table.sum()
        r, k = table.shape
        phi2 = chi2 / max(n, 1)
        return float(np.sqrt(phi2 / max(min(k - 1, r - 1), 1)))

    # Define forced continuous variables per user's requirement and treat all others
    # (excluding ID and targets) as categorical for baseline stats.
    forced_cont_base = ['age', 'hear', 'eyesight_distance', 'cesd10', 'adlab_c', 'iadl', 'srh']
    fi_col_forced = find_fi2011_col(df)
    if fi_col_forced:
        forced_cont_base.append(fi_col_forced)
    cont_vars_for_tests = [c for c in forced_cont_base if c in df.columns]
    targets_present = [c for c in TARGETS if c in df.columns]
    cat_vars = [c for c in df.columns if c not in set(cont_vars_for_tests + ['ID'] + targets_present)]
    # categorical/binary vs targets: chi-square
    cat_rows = []
    for var in cat_vars:
        for tgt in [c for c in TARGETS if c in df.columns]:
            tab = pd.crosstab(df[var], df[tgt])
            if stats is not None:
                try:
                    chi2, p, dof, _ = stats.chi2_contingency(tab.fillna(0).values)
                except Exception:
                    chi2, p, dof = np.nan, np.nan, np.nan
            else:
                chi2, p, dof = np.nan, np.nan, np.nan
            cv = _cramers_v(tab.fillna(0).values) if tab.size else np.nan
            cat_rows.append({'variable': var, 'target': tgt, 'chi2': chi2, 'dof': dof, 'pvalue': p, 'cramers_v': cv})
    # Export categorical tests with presentation-friendly p-values
    # p-values are formatted as '<0.001' when below threshold; otherwise show with 3 decimals
    def _fmt_p(v, threshold: float = 1e-3, decimals: int = 3):
        try:
            if pd.isna(v):
                return 'NA'
            v = float(v)
            if v < threshold:
                return f'<{threshold:.{decimals}f}'
            return f'{v:.{decimals}f}'
        except Exception:
            return str(v)

    df_cat_tests = pd.DataFrame(cat_rows)
    if 'pvalue' in df_cat_tests.columns:
        df_cat_tests['pvalue'] = df_cat_tests['pvalue'].apply(_fmt_p)
        df_cat_tests = df_cat_tests.rename(columns={
            'pvalue': 'p (Chi-square)',
            'cramers_v': "Cramer's V",
        })
    # Reorder columns for readability if present
    col_order = [c for c in ['variable','target','chi2','dof','p (Chi-square)',"Cramer's V"] if c in df_cat_tests.columns]
    rest = [c for c in df_cat_tests.columns if c not in col_order]
    df_cat_tests = df_cat_tests[col_order + rest]
    try:
        df_cat_tests.to_csv(STATS_DIR / 'categorical_tests.csv', index=False, float_format='%.3f')
    except PermissionError:
        # If the CSV is open (e.g., in Excel), write to a side file instead of failing the run
        alt = STATS_DIR / 'categorical_tests.formatted.csv'
        df_cat_tests.to_csv(alt, index=False, float_format='%.3f')
        print(f'[warn] categorical_tests.csv is locked; wrote to {alt.name} instead')

    # continuous vs targets: Kruskal-Wallis across classes + Spearman rho with ordinal-coded target
    cont_rows = []
    for var in cont_vars_for_tests:
        vals = pd.to_numeric(df[var], errors='coerce')
        for tgt in [c for c in TARGETS if c in df.columns]:
            lab = df[tgt]
            # Kruskal across groups
            if stats is not None:
                try:
                    groups = [vals[lab == g].dropna().values for g in sorted(pd.unique(lab.dropna()))]
                    groups = [g for g in groups if len(g) > 0]
                    if len(groups) >= 2:
                        H, p_kw = stats.kruskal(*groups)
                    else:
                        H, p_kw = np.nan, np.nan
                except Exception:
                    H, p_kw = np.nan, np.nan
                # Spearman rho (treat target as ordinal)
                try:
                    rho, p_s = stats.spearmanr(vals, lab, nan_policy='omit')
                except Exception:
                    rho, p_s = np.nan, np.nan
            else:
                H, p_kw, rho, p_s = np.nan, np.nan, np.nan, np.nan
            cont_rows.append({'variable': var, 'target': tgt, 'kruskal_H': H, 'kruskal_p': p_kw, 'spearman_rho': rho, 'spearman_p': p_s})
    # Export continuous tests with formatted p-values and method names in column headers
    df_cont_tests = pd.DataFrame(cont_rows)
    if 'kruskal_p' in df_cont_tests.columns:
        df_cont_tests['kruskal_p'] = df_cont_tests['kruskal_p'].apply(_fmt_p)
    if 'spearman_p' in df_cont_tests.columns:
        df_cont_tests['spearman_p'] = df_cont_tests['spearman_p'].apply(_fmt_p)
    df_cont_tests = df_cont_tests.rename(columns={
        'kruskal_H': 'H (Kruskal-Wallis)',
        'kruskal_p': 'p (Kruskal-Wallis)',
        'spearman_rho': 'rho (Spearman)',
        'spearman_p': 'p (Spearman)'
    })
    # Reorder columns if present
    col_order2 = [c for c in ['variable','target','H (Kruskal-Wallis)','p (Kruskal-Wallis)','rho (Spearman)','p (Spearman)'] if c in df_cont_tests.columns]
    rest2 = [c for c in df_cont_tests.columns if c not in col_order2]
    df_cont_tests = df_cont_tests[col_order2 + rest2]
    try:
        df_cont_tests.to_csv(STATS_DIR / 'continuous_tests.csv', index=False, float_format='%.3f')
    except PermissionError:
        alt = STATS_DIR / 'continuous_tests.formatted.csv'
        df_cont_tests.to_csv(alt, index=False, float_format='%.3f')
        print(f'[warn] continuous_tests.csv is locked; wrote to {alt.name} instead')

    # Build baseline-by-group tables (counts/percentages for categoricals; mean/SD for continuous) per target
    def _n_pct(n, den):
        try:
            pct = 100.0 * n / max(den, 1)
            return f'{int(n)} ({pct:.1f}%)'
        except Exception:
            return f'{int(n)}'

    def _mean_sd(s: pd.Series) -> str:
        s = pd.to_numeric(s, errors='coerce')
        return f'{s.mean():.2f} ({s.std():.2f})'

    def _map_level(var: str, val):
        mp = LABEL_MAPS.get(var)
        if mp is None:
            return val
        try:
            return mp.get(val, mp.get(int(val), val))
        except Exception:
            return val

    for tgt in [c for c in TARGETS if c in df.columns]:
        groups = sorted(pd.unique(df[tgt].dropna()))
        g_sizes = {g: int((df[tgt] == g).sum()) for g in groups}
        # categorical
        cat_table_rows = []
        for var in cat_vars:
            levels = sorted(pd.unique(df[var].dropna()))
            if len(levels) == 0:
                continue
            for lvl in levels:
                row = {'variable': var, 'level': _map_level(var, lvl)}
                for g in groups:
                    n = int(((df[var] == lvl) & (df[tgt] == g)).sum())
                    row[f'group_{g}'] = _n_pct(n, g_sizes[g])
                match = df_cat_tests[(df_cat_tests['variable'] == var) & (df_cat_tests['target'] == tgt)]
                row['p (Chi-square)'] = match['p (Chi-square)'].iloc[0] if not match.empty else ''
                cat_table_rows.append(row)
        cat_table = pd.DataFrame(cat_table_rows)

        # continuous: use core set present in df
        cont_vars_list = [c for c in ['age','hear','eyesight_distance','cesd10','adlab_c','iadl','srh'] if c in df.columns]
        fi_col2 = find_fi2011_col(df)
        if fi_col2:
            cont_vars_list.append(fi_col2)
        cont_table_rows = []
        for var in cont_vars_list:
            row = {'variable': var}
            for g in groups:
                s = df.loc[df[tgt] == g, var]
                row[f'group_{g}'] = _mean_sd(s)
            match = df_cont_tests[(df_cont_tests['variable'] == var) & (df_cont_tests['target'] == tgt)]
            row['p (Kruskal-Wallis)'] = match['p (Kruskal-Wallis)'].iloc[0] if not match.empty else ''
            cont_table_rows.append(row)
        cont_table = pd.DataFrame(cont_table_rows)

        per_tgt_dir = OUT_DIR / 'baseline_by_group'
        per_tgt_dir.mkdir(parents=True, exist_ok=True)
        cat_table.to_csv(per_tgt_dir / f'categorical_{tgt}.csv', index=False)
        cont_table.to_csv(per_tgt_dir / f'continuous_{tgt}.csv', index=False)
        try:
            with pd.ExcelWriter(OUT_DIR / f'baseline_by_group_{tgt}.xlsx') as w:
                cat_table.to_excel(w, sheet_name='categorical', index=False)
                cont_table.to_excel(w, sheet_name='continuous', index=False)
        except Exception:
            pass

    print('Baseline tables written to', OUT_DIR, '| Feature screening to', FS_DIR, '| Baseline stats to', STATS_DIR)

if __name__ == '__main__':
    main()
